"""Release gate: decides whether a model version may be registered.

The SAME thresholds (config/gate.json) are used in two places:
  * pipeline.py turns them into a SageMaker ConditionStep (cloud gate), and
  * this module checks them locally (tests/test_gate.py, scripts/local_gate_check.py).
"""

import json
from pathlib import Path

GATE_FILE = Path(__file__).resolve().parent.parent / "config" / "gate.json"

# metric name in evaluation.json  ->  threshold key in gate.json
RULES = {
    "macro_f1": "macro_f1_min",
    "accuracy": "accuracy_min",
    "min_class_recall": "min_class_recall_min",
}


def load_thresholds(path: Path = GATE_FILE) -> dict:
    with open(path) as f:
        cfg = json.load(f)
    return {key: float(cfg[key]) for key in RULES.values()}


def check_gate(metrics: dict, thresholds: dict | None = None) -> tuple[bool, list[str]]:
    """Return (passed, reasons). A missing metric is a failure, never a pass."""
    thresholds = thresholds or load_thresholds()
    reasons = []
    for metric, key in RULES.items():
        value = metrics.get(metric)
        if value is None:
            reasons.append(f"{metric} missing from evaluation report")
        elif float(value) < thresholds[key]:
            reasons.append(f"{metric}={float(value):.4f} below {thresholds[key]:.2f}")
    return (not reasons, reasons)
