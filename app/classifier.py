"""Calls the deployed CNN on the SageMaker serverless endpoint (IAM-authenticated)."""

import io
import json

from PIL import Image, UnidentifiedImageError

from config import CLASSES, IMG_SIZE


class BadImage(ValueError):
    pass


class ClassifierUnavailable(Exception):
    pass


def to_instances(image_bytes: bytes) -> list:
    """Decode -> RGB -> 224x224 -> nested list of 0-255 ints. The model rescales itself."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = img.convert("RGB").resize(IMG_SIZE)
    except (UnidentifiedImageError, OSError) as exc:
        raise BadImage("File is not a readable image") from exc
    data = img.tobytes()          # RGB bytes, row by row
    w, h = IMG_SIZE
    return [[list(data[(r * w + c) * 3:(r * w + c) * 3 + 3]) for c in range(w)] for r in range(h)]


def classify(image_bytes: bytes, runtime_client, endpoint_name: str) -> dict:
    body = json.dumps({"instances": [to_instances(image_bytes)]})
    try:
        resp = runtime_client.invoke_endpoint(EndpointName=endpoint_name,
                                              ContentType="application/json", Body=body)
        probs = json.loads(resp["Body"].read())["predictions"][0]
    except Exception as exc:
        raise ClassifierUnavailable(type(exc).__name__) from exc

    if len(probs) != len(CLASSES):
        raise ClassifierUnavailable(f"unexpected output length {len(probs)}")
    ranked = sorted(zip(CLASSES, probs), key=lambda kv: kv[1], reverse=True)
    return {
        "predicted_class": ranked[0][0],
        "confidence": round(float(ranked[0][1]), 4),
        "top3": [{"class": c, "probability": round(float(p), 4)} for c, p in ranked[:3]],
    }
