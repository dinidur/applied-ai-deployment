"""Local release-gate check - the "failed model" demonstration.

    python scripts/local_gate_check.py tests/fixtures/eval_mp3_model.json        # PASS, exit 0
    python scripts/local_gate_check.py tests/fixtures/eval_untrained_model.json  # FAIL, exit 1
    python scripts/local_gate_check.py --untrained                               # build a real
        untrained CNN, score it on random images, and show the gate rejecting it (needs TensorFlow)

Exit code 1 on failure, so CI can use it as a hard stop.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from gate import check_gate, load_thresholds  # noqa: E402


def untrained_model_metrics(n_images: int = 100, seed: int = 0) -> dict:
    import numpy as np
    import tensorflow as tf
    from metrics import classification_metrics
    from model_def import CLASSES, build_cnn, build_serving_model

    tf.keras.utils.set_random_seed(seed)
    model = build_serving_model(build_cnn())          # random weights, never trained
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 256, size=(n_images, 224, 224, 3)).astype("float32")
    y_true = rng.integers(0, len(CLASSES), size=n_images)
    y_pred = np.argmax(model.predict(x, verbose=0), axis=1)
    return classification_metrics(y_true, y_pred, CLASSES)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("evaluation_json", nargs="?")
    p.add_argument("--untrained", action="store_true")
    args = p.parse_args()

    if args.untrained:
        metrics = untrained_model_metrics()
        source = "untrained CNN on random images"
    elif args.evaluation_json:
        metrics = json.loads(Path(args.evaluation_json).read_text())
        source = args.evaluation_json
    else:
        p.error("give an evaluation.json path or --untrained")

    passed, reasons = check_gate(metrics)
    print(f"Source     : {source}")
    print(f"Thresholds : {load_thresholds()}")
    print(f"Metrics    : macro_f1={metrics.get('macro_f1')} accuracy={metrics.get('accuracy')} "
          f"min_class_recall={metrics.get('min_class_recall')}")
    if passed:
        print("RESULT     : PASS - model may be registered (PendingManualApproval)")
        return 0
    print("RESULT     : FAIL - model is NOT registered")
    for r in reasons:
        print("  -", r)
    return 1


if __name__ == "__main__":
    sys.exit(main())
