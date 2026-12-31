"""Pipeline step (pretrained mode) - package the already-trained MP3 CNN for SageMaker.

REUSES the model trained in Noob Dev MP3 (src/Notebook/best_cnn.keras, test macro F1 0.823)
instead of retraining it, as the assessment allows. The model is still evaluated and
gated by the pipeline before it can be registered - reuse does not skip the release checks.

The weights are copied layer by layer into a freshly built network (model_def.build_cnn),
so the step does not depend on the exact Keras version the file was saved with.

Input : /opt/ml/processing/input/model/best_cnn.keras
Output: /opt/ml/processing/output/model.tar.gz   (same layout as a training job's artifact:
        1/ TF-Serving SavedModel, model.keras, classes.json)
"""

import io
import json
import os
import re
import tarfile
import tempfile
import zipfile

import h5py
import tensorflow as tf

from model_def import CLASSES, build_cnn, build_serving_model

BASE = os.environ.get("PROCESSING_BASE", "/opt/ml/processing")


def _ordered(groups: dict, prefix: str) -> list:
    """conv2d, conv2d_1, conv2d_2 ... sorted by their numeric suffix."""
    names = [n for n in groups if re.fullmatch(rf"{prefix}(_\d+)?", n)]
    def index(name: str) -> int:
        rest = name[len(prefix):]          # "" or "_3"
        return int(rest[1:]) if rest else 0
    return sorted(names, key=index)


def load_mp3_weights(model: tf.keras.Model, keras_file: str) -> None:
    with zipfile.ZipFile(keras_file) as z:
        h5 = h5py.File(io.BytesIO(z.read("model.weights.h5")), "r")
    saved = h5["layers"]
    for kind, layer_cls in (("conv2d", tf.keras.layers.Conv2D),
                            ("batch_normalization", tf.keras.layers.BatchNormalization),
                            ("dense", tf.keras.layers.Dense)):
        targets = [l for l in model.layers if isinstance(l, layer_cls)]
        sources = _ordered(saved, kind)
        if len(targets) != len(sources):
            raise ValueError(f"{kind}: model has {len(targets)} layers, file has {len(sources)}")
        for layer, name in zip(targets, sources):
            v = saved[name]["vars"]
            layer.set_weights([v[str(i)][()] for i in range(len(v))])


def main() -> None:
    src = os.path.join(BASE, "input", "model", "best_cnn.keras")
    cnn = build_cnn()
    load_mp3_weights(cnn, src)
    serving = build_serving_model(cnn)

    out_dir = os.path.join(BASE, "output")
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        serving.export(os.path.join(tmp, "1"))
        serving.save(os.path.join(tmp, "model.keras"))
        with open(os.path.join(tmp, "classes.json"), "w") as f:
            json.dump(CLASSES, f)
        with tarfile.open(os.path.join(out_dir, "model.tar.gz"), "w:gz") as tar:
            for name in os.listdir(tmp):
                tar.add(os.path.join(tmp, name), arcname=name)
    print("Packaged pretrained MP3 model ->", os.path.join(out_dir, "model.tar.gz"))


if __name__ == "__main__":
    main()
