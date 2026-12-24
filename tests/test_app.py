"""Foundation-model integration tests with fake AWS clients (no AWS account needed).

Covers: happy path, PII redaction, output validation, output safety, guardrail block,
and every dependency failure the app must survive.
"""

import base64
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import config  # noqa: E402
import handler  # noqa: E402
from output_guard import OutputRejected, validate  # noqa: E402
from pii import PIIProtectionError, redact  # noqa: E402

NOTES = ROOT / "data" / "synthetic" / "notes"


# ---------- fakes ----------
class Body:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data


class FakeRuntime:
    def __init__(self, probs=None, error=None):
        self.probs, self.error = probs, error

    def invoke_endpoint(self, **kw):
        if self.error:
            raise self.error
        return {"Body": Body(json.dumps({"predictions": [self.probs]}).encode())}


class FakeBedrock:
    def __init__(self, text=None, stop="end_turn", error=None):
        self.text, self.stop, self.error, self.calls = text, stop, error, []

    def converse(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return {"stopReason": self.stop,
                "output": {"message": {"content": [{"text": self.text}]}}}


class FakeComprehend:
    def __init__(self, entities=(), error=None):
        self.entities, self.error = list(entities), error

    def detect_pii_entities(self, Text, LanguageCode):
        if self.error:
            raise self.error
        return {"Entities": self.entities}


def probs_for(idx, p=0.9):
    rest = (1 - p) / 9
    return [p if i == idx else rest for i in range(10)]


BROWN_SPOT = config.CLASSES.index("brown_spot")
GOOD_FM = json.dumps({
    "disease": "brown_spot",
    "summary": "Brown spot is a fungal disease linked to weak, nutrient-poor plants.",
    "actions": ["Use clean seed.", "Keep the field well drained.", "Remove infected stubble."],
    "see_officer_if": "Spots spread to most leaves or before using any chemical.",
})


def make_event(note=""):
    buf = io.BytesIO()
    Image.new("RGB", (300, 300), (90, 140, 60)).save(buf, format="JPEG")
    return {"body": json.dumps({"image_base64": base64.b64encode(buf.getvalue()).decode(),
                                "farmer_note": note, "district": "Gampaha"})}


@pytest.fixture
def wire(monkeypatch):
    """Install fake clients; returns a function to set them per test."""
    def _wire(runtime=None, bedrock=None, comprehend=None):
        monkeypatch.setattr(handler, "_clients", {
            "sagemaker-runtime": runtime or FakeRuntime(probs_for(BROWN_SPOT)),
            "bedrock-runtime": bedrock or FakeBedrock(GOOD_FM),
            "comprehend": comprehend or FakeComprehend(),
        })
        monkeypatch.setattr(config, "USE_COMPREHEND", True)
    return _wire


def call(note=""):
    resp = handler.lambda_handler(make_event(note), None)
    return resp["statusCode"], json.loads(resp["body"])


# ---------- happy path ----------
def test_happy_path_uses_foundation_model(wire):
    wire()
    status, body = call(NOTES.joinpath("03_clean.txt").read_text())
    assert status == 200
    assert body["prediction"]["predicted_class"] == "brown_spot"
    assert body["advice_source"] == "foundation_model"
    assert body["disclaimer"]


# ---------- PII ----------
def test_pii_is_removed_before_bedrock(wire):
    bedrock = FakeBedrock(GOOD_FM)
    name = "Nimal Perera"
    note = NOTES.joinpath("01_with_pii.txt").read_text()
    start = note.index(name)
    wire(bedrock=bedrock, comprehend=FakeComprehend([
        {"Type": "NAME", "BeginOffset": start, "EndOffset": start + len(name), "Score": 0.99}]))
    status, body = call(note)
    sent = json.dumps(bedrock.calls[0])
    for secret in ("Nimal", "198512345678", "077 123 4567"):
        assert secret not in sent
    assert set(body["pii_redacted"]) >= {"NIC", "PHONE"}


def test_regex_catches_old_nic_email_landline():
    text, found = redact(NOTES.joinpath("04_old_nic_email.txt").read_text(), use_comprehend=False)
    assert "851234567V" not in text and "kamala.farm@example.com" not in text
    assert "0112 345678" not in text
    assert set(found) == {"NIC", "EMAIL", "PHONE"}


def test_comprehend_failure_fails_closed(wire):
    bedrock = FakeBedrock(GOOD_FM)
    wire(bedrock=bedrock, comprehend=FakeComprehend(error=TimeoutError()))
    status, body = call("some note")
    assert status == 200 and body["advice_source"] == "fallback"
    assert body["fallback_reason"] == "pii_check_failed"
    assert bedrock.calls == []          # note never left the system


def test_redact_without_client_raises():
    with pytest.raises(PIIProtectionError):
        redact("hello", comprehend_client=None, use_comprehend=True)


# ---------- output validation ----------
@pytest.mark.parametrize("bad, why", [
    ("Sure! Here is some advice.", "no JSON"),
    ('{"disease": "brown_spot", "summary": "x"}', "missing keys"),
    (json.dumps({**json.loads(GOOD_FM), "disease": "blast"}), "disagrees with classifier"),
    (json.dumps({**json.loads(GOOD_FM), "actions": []}), "empty actions"),
    (json.dumps({**json.loads(GOOD_FM), "extra": 1}), "unexpected key"),
])
def test_invalid_output_rejected(bad, why):
    with pytest.raises(OutputRejected):
        validate(bad, "brown_spot")


def test_json_in_code_fence_is_accepted():
    assert validate(f"```json\n{GOOD_FM}\n```", "brown_spot")["actions"]


# ---------- output safety ----------
@pytest.mark.parametrize("unsafe", [
    "Spray 20 ml per litre of fungicide.",
    "Use carbofuran on the field.",
    "Call 077 123 4567 for help.",
    "See https://example.com for products.",
])
def test_unsafe_output_never_reaches_user(wire, unsafe):
    fm = json.dumps({**json.loads(GOOD_FM), "actions": [unsafe]})
    wire(bedrock=FakeBedrock(fm))
    _, body = call("note")
    assert body["advice_source"] == "fallback"
    assert unsafe not in json.dumps(body)


def test_guardrail_block_falls_back(wire):
    wire(bedrock=FakeBedrock("blocked", stop="guardrail_intervened"))
    _, body = call(NOTES.joinpath("02_prompt_injection.txt").read_text())
    assert body["advice_source"] == "fallback" and body["fallback_reason"] == "guardrail_blocked"


# ---------- dependency failures ----------
def test_bedrock_down_returns_static_advice(wire):
    wire(bedrock=FakeBedrock(error=ConnectionError("bedrock down")))
    status, body = call("note")
    assert status == 200
    assert body["advice_source"] == "fallback" and body["fallback_reason"] == "fm_unavailable"
    assert body["advice"]["actions"]


def test_endpoint_down_returns_503_not_a_guess(wire):
    wire(runtime=FakeRuntime(error=TimeoutError()))
    status, body = call("note")
    assert status == 503 and "prediction" not in body


def test_low_confidence_skips_fm(wire):
    bedrock = FakeBedrock(GOOD_FM)
    wire(runtime=FakeRuntime(probs_for(BROWN_SPOT, p=0.3)), bedrock=bedrock)
    _, body = call("note")
    assert body["advice_source"] == "none" and bedrock.calls == []


def test_bad_input_is_400(wire):
    wire()
    resp = handler.lambda_handler({"body": json.dumps({"image_base64": "not-base64!!"})}, None)
    assert resp["statusCode"] == 400


def test_fallback_advice_is_itself_safe():
    """The static advice must pass the same safety rules we apply to the model."""
    from fallback import static_advice
    for disease in config.CLASSES:
        adv = static_advice(disease)
        fake = json.dumps({"disease": disease, **adv})
        validate(fake, disease)
