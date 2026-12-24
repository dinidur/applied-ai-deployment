"""AWS Lambda behind API Gateway (AWS_IAM auth). One request = one leaf photo (+ optional note).

Flow
  1. validate input                       -> 400 on bad input
  2. CNN on SageMaker endpoint            -> 503 if unavailable (never a made-up label)
  3. low confidence?                      -> return result, ask for re-shoot, NO FM call
  4. redact PII from the note (fail closed)
  5. Bedrock + guardrail
  6. validate + safety-check FM output
  any failure in 4-6                      -> pre-reviewed static advice, flagged as fallback

Request  POST /diagnose  {"image_base64": "...", "farmer_note": "...", "district": "..."}
"""

import base64
import binascii
import json
import logging
import time

import boto3
from botocore.config import Config

import config
from classifier import BadImage, ClassifierUnavailable, classify
from fallback import static_advice
from fm import FMBlocked, FMUnavailable, generate_advice
from output_guard import OutputRejected, validate
from pii import PIIProtectionError, redact

log = logging.getLogger()
log.setLevel(logging.INFO)

# Tight timeouts + limited retries: a slow dependency must not hang the request.
_RUNTIME_CFG = Config(connect_timeout=3, read_timeout=20, retries={"max_attempts": 2, "mode": "standard"})
_BEDROCK_CFG = Config(connect_timeout=3, read_timeout=15, retries={"max_attempts": 3, "mode": "adaptive"})
_clients: dict = {}


def _client(name: str):
    if name not in _clients:
        cfg = {"sagemaker-runtime": _RUNTIME_CFG, "bedrock-runtime": _BEDROCK_CFG}.get(name)
        _clients[name] = boto3.client(name, config=cfg)
    return _clients[name]


def _response(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"Content-Type": "application/json"},
            "body": json.dumps(body)}


def _log(event: str, **fields) -> None:
    # Structured logs. The note text and image are never logged.
    log.info(json.dumps({"event": event, **fields}))


def _parse(event: dict) -> tuple[bytes, str, str]:
    try:
        body = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        raise BadImage("Body must be JSON")
    b64 = body.get("image_base64")
    if not isinstance(b64, str) or not b64:
        raise BadImage("image_base64 is required")
    try:
        image = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise BadImage("image_base64 is not valid base64")
    if len(image) > config.MAX_IMAGE_BYTES:
        raise BadImage("Image is too large")
    note = body.get("farmer_note") or ""
    district = body.get("district") or ""
    if not isinstance(note, str) or not isinstance(district, str):
        raise BadImage("farmer_note and district must be text")
    return image, note[:config.MAX_NOTE_CHARS], district[:50]


def lambda_handler(event, context):
    started = time.time()
    try:
        image, note, district = _parse(event)
        prediction = classify(image, _client("sagemaker-runtime"), config.ENDPOINT_NAME)
    except BadImage as exc:
        return _response(400, {"error": "bad_request", "message": str(exc)})
    except ClassifierUnavailable as exc:
        _log("classifier_unavailable", reason=str(exc))
        return _response(503, {"error": "classifier_unavailable",
                               "message": "The disease classifier is unavailable. Please try again shortly."})

    result = {"prediction": prediction, "advice": None, "advice_source": "none",
              "pii_redacted": [], "disclaimer": config.DISCLAIMER}
    disease = prediction["predicted_class"]

    # 3. low confidence - do not dress up a weak guess with fluent FM text
    if prediction["confidence"] < config.LOW_CONFIDENCE:
        result["message"] = ("Low confidence. Please take a clearer photo of a single leaf in "
                             "daylight, or show the plant to an extension officer.")
        _log("low_confidence", disease=disease, confidence=prediction["confidence"])
        return _response(200, result)

    fallback_reason = None
    try:
        safe_note, pii_types = redact(note, _client("comprehend") if config.USE_COMPREHEND else None,
                                      use_comprehend=config.USE_COMPREHEND)
        result["pii_redacted"] = pii_types
        raw = generate_advice(_client("bedrock-runtime"), disease, prediction["confidence"],
                              safe_note, district)
        result["advice"] = validate(raw, disease)
        result["advice_source"] = "foundation_model"
    except PIIProtectionError as exc:
        fallback_reason = f"pii_check_failed:{exc}"          # fail closed: FM never called
    except FMBlocked:
        fallback_reason = "guardrail_blocked"
    except FMUnavailable as exc:
        fallback_reason = f"fm_unavailable:{exc}"
    except OutputRejected as exc:
        fallback_reason = f"output_rejected:{exc}"

    if fallback_reason:
        result["advice"] = static_advice(disease)
        result["advice_source"] = "fallback"
        result["fallback_reason"] = fallback_reason.split(":")[0]

    _log("diagnosis", disease=disease, confidence=prediction["confidence"],
         advice_source=result["advice_source"], fallback_reason=fallback_reason,
         pii_types=result["pii_redacted"], latency_ms=int((time.time() - started) * 1000))
    return _response(200, result)
