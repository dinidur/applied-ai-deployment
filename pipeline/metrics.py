"""Classification metrics in plain numpy (no scikit-learn needed in the TF container).

Used by evaluate.py in the pipeline and by tests/test_gate.py locally, so the numbers
the gate sees are computed the same way in both places.
"""

import numpy as np


def classification_metrics(y_true, y_pred, class_names) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per_class = {}
    f1s, supports = [], []
    for i, name in enumerate(class_names):
        tp = int(np.sum((y_pred == i) & (y_true == i)))
        fp = int(np.sum((y_pred == i) & (y_true != i)))
        fn = int(np.sum((y_pred != i) & (y_true == i)))
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": round(precision, 4), "recall": round(recall, 4),
                           "f1": round(f1, 4), "support": support}
        if support:
            f1s.append(f1)
            supports.append(support)

    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = float(np.average(f1s, weights=supports)) if f1s else 0.0
    recalls = [v["recall"] for v in per_class.values() if v["support"]]
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "min_class_recall": round(min(recalls), 4) if recalls else 0.0,
        "n_test_images": int(len(y_true)),
        "per_class": per_class,
    }
