"""All runtime settings come from environment variables (set in infra/template.yaml).
No secrets live here: AWS access comes from the Lambda's IAM role."""

import os

ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "paddy-cnn-endpoint")
BEDROCK_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")
GUARDRAIL_ID = os.environ.get("GUARDRAIL_ID", "")
GUARDRAIL_VERSION = os.environ.get("GUARDRAIL_VERSION", "DRAFT")

LOW_CONFIDENCE = float(os.environ.get("LOW_CONFIDENCE", "0.60"))   # below this: no FM advice
USE_COMPREHEND = os.environ.get("USE_COMPREHEND", "true").lower() == "true"
MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", str(3 * 1024 * 1024)))
MAX_NOTE_CHARS = int(os.environ.get("MAX_NOTE_CHARS", "1000"))

CLASSES = [
    "bacterial_leaf_blight", "bacterial_leaf_streak", "bacterial_panicle_blight",
    "blast", "brown_spot", "dead_heart", "downy_mildew", "hispa", "normal", "tungro",
]
IMG_SIZE = (224, 224)

DISCLAIMER = ("This is decision support, not a diagnosis. Confirm with your local "
              "agricultural extension officer before any spray or treatment decision.")
