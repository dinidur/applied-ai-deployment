"""Pipeline step 3 - score the trained model on the held-out test split.

Runs in a SageMaker Processing job (TensorFlow container). Writes evaluation.json, which:
  * the ConditionStep (release gate) reads with JsonGet, and
  * is attached to the registered model version as its model-quality metrics.
"""

import json
import os
import tarfile

import numpy as np
import tensorflow as tf

from metrics import classification_metrics
from model_def import CLASSES, IMG_SIZE

BASE = "/opt/ml/processing"


def main() -> None:
    model_dir = os.path.join(BASE, "model")
    with tarfile.open(os.path.join(model_dir, "model.tar.gz")) as tar:
        tar.extractall(model_dir)
    model = tf.keras.models.load_model(os.path.join(model_dir, "model.keras"))

    # Serving model rescales internally, so feed raw 0-255 pixels - exactly what the endpoint gets.
    test_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(BASE, "test"), labels="inferred", label_mode="int",
        class_names=CLASSES, image_size=IMG_SIZE, batch_size=32, shuffle=False)

    y_true, y_pred = [], []
    for x, y in test_ds:
        y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
        y_true.extend(y.numpy())

    report = classification_metrics(y_true, y_pred, CLASSES)
    # Same numbers in the shape SageMaker Model Registry displays as "model quality".
    report["multiclass_classification_metrics"] = {
        "accuracy": {"value": report["accuracy"], "standard_deviation": "NaN"},
        "weighted_f1": {"value": report["weighted_f1"], "standard_deviation": "NaN"},
    }
    print(json.dumps({k: report[k] for k in ("accuracy", "macro_f1", "min_class_recall")}))

    out_dir = os.path.join(BASE, "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "evaluation.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
