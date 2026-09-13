"""Append one training run to experiments.csv.

Call this at the end of a training cell so the log is written when the run
finishes, instead of being reconstructed from memory afterwards.

    from experiments.track import log_run
    log_run("exp-05", history, config={...}, test_metrics={...},
            outcome="...", evidence="notebook cells 50, 54, 56")
"""

from __future__ import annotations

import csv
import datetime as _dt
import pathlib

CSV_PATH = pathlib.Path(__file__).resolve().parent / "experiments.csv"

FIELDS = [
    "run_id", "date", "status", "architecture", "generators", "class_weights",
    "params", "epochs_planned", "epochs_run", "best_epoch", "start_loss",
    "best_val_accuracy", "best_val_loss", "test_accuracy", "macro_f1",
    "weighted_f1", "outcome", "evidence",
]

NOT_RECORDED = "not recorded"


def _best(values, mode: str):
    """Best value in a history series, and the 1-based epoch it came from."""
    if not values:
        return NOT_RECORDED, NOT_RECORDED
    pick = max(values) if mode == "max" else min(values)
    return round(float(pick), 4), values.index(pick) + 1


def log_run(
    run_id: str,
    history=None,
    *,
    config: dict | None = None,
    test_metrics: dict | None = None,
    outcome: str = "",
    evidence: str = "",
    status: str = "final",
) -> dict:
    """Write one row and return it.

    `history` is the object returned by `model.fit`. Anything it cannot supply
    is written as "not recorded" rather than guessed.
    """
    config = dict(config or {})
    test_metrics = dict(test_metrics or {})

    hist = getattr(history, "history", {}) if history is not None else {}
    val_acc = list(hist.get("val_accuracy", []))
    val_loss = list(hist.get("val_loss", []))
    loss = list(hist.get("loss", []))

    best_va, best_va_epoch = _best(val_acc, "max")
    best_vl, best_vl_epoch = _best(val_loss, "min")

    row = {f: NOT_RECORDED for f in FIELDS}
    row.update(
        run_id=run_id,
        date=_dt.date.today().isoformat(),
        status=status,
        epochs_run=len(loss) if loss else NOT_RECORDED,
        best_epoch=best_vl_epoch if best_vl_epoch != NOT_RECORDED else NOT_RECORDED,
        start_loss=round(float(loss[0]), 4) if loss else NOT_RECORDED,
        best_val_accuracy=best_va,
        best_val_loss=best_vl,
        outcome=outcome or NOT_RECORDED,
        evidence=evidence or NOT_RECORDED,
    )
    for key, value in {**config, **test_metrics}.items():
        if key in row:
            row[key] = value

    write_header = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"logged {run_id} -> {CSV_PATH.name}")
    return row


def read_log() -> list[dict]:
    """Every run recorded so far, oldest first."""
    if not CSV_PATH.exists():
        return []
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summary() -> None:
    """Print a compact table of the runs — handy at the end of a notebook."""
    rows = read_log()
    if not rows:
        print("no runs logged yet")
        return
    head = f"{'run':8s} {'status':11s} {'macro F1':>9s} {'test acc':>9s}  outcome"
    print(head)
    print("-" * 96)
    for r in rows:
        print(f"{r['run_id']:8s} {r['status']:11s} {r['macro_f1']:>9s} "
              f"{r['test_accuracy']:>9s}  {r['outcome'][:52]}")


if __name__ == "__main__":
    summary()
