"""Local test of the release gate (assessment: "handles a model that fails the criteria")."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from gate import check_gate, load_thresholds  # noqa: E402
from metrics import classification_metrics  # noqa: E402

FIX = ROOT / "tests" / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text())


def test_good_model_passes_gate():
    passed, reasons = check_gate(load("eval_mp3_model.json"))
    assert passed, reasons


def test_untrained_model_is_rejected():
    passed, reasons = check_gate(load("eval_untrained_model.json"))
    assert not passed
    assert len(reasons) == 3   # fails all three rules


def test_one_weak_class_is_enough_to_reject():
    m = load("eval_mp3_model.json") | {"min_class_recall": 0.40}
    passed, reasons = check_gate(m)
    assert not passed and "min_class_recall" in reasons[0]


def test_missing_metric_is_a_failure_not_a_pass():
    m = load("eval_mp3_model.json")
    del m["macro_f1"]
    passed, reasons = check_gate(m)
    assert not passed and "missing" in reasons[0]


def test_thresholds_match_config_file():
    cfg = json.loads((ROOT / "config" / "gate.json").read_text())
    assert load_thresholds()["macro_f1_min"] == cfg["macro_f1_min"]


def test_metrics_function():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["a", "b"])
    assert m["accuracy"] == 0.75
    assert m["per_class"]["a"]["recall"] == 0.5
    assert m["min_class_recall"] == 0.5


@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None, reason="TensorFlow not installed")
def test_real_untrained_cnn_is_rejected():
    sys.path.insert(0, str(ROOT / "scripts"))
    from local_gate_check import untrained_model_metrics
    passed, _ = check_gate(untrained_model_metrics(n_images=40))
    assert not passed
