# Experiment log

Every training configuration tried on this project, why each one was rejected,
and what it changed in the next run.

`experiments.csv` is the machine-readable version of the table below.
`track.py` appends a new row from a Keras `History` object, so future runs are
logged the moment they finish rather than reconstructed afterwards.

> **Honesty note.** Runs 01–03 were diagnosed and abandoned before a full
> evaluation, so no test metrics exist for them. Those fields read
> `not recorded` rather than carrying an invented number. The `evidence`
> column names the notebook cell each row is taken from.

---

## The four runs

| Run | Change from the previous run | Result | Verdict |
| --- | --- | --- | --- |
| **exp-01** | Baseline: 2 conv blocks, `Flatten`, `Dense(128)` | Starting loss **6.97** (expected ≈ 2.3 for 10 classes); 11.9 M parameters, 99.9% of them in one Dense layer | Rejected |
| **exp-02** | Replaced `Flatten` with `GlobalAveragePooling2D` | Model dropped to 720 K parameters and started learning, but validation accuracy jumped around between epochs | Rejected |
| **exp-03** | Split the generators: augment training only | Validation curve became readable. The three rarest classes were still being ignored by the loss | Rejected |
| **exp-04** | Added class weights (0.59 – 3.09) | **Test accuracy 0.8316, macro F1 0.8228**, and all three rare classes above the macro average | **Accepted** |

## What each run taught

### exp-01 — the parameter-count bug

`Flatten()` after two convolution blocks produced 93,312 features. The
`Dense(128)` layer behind it therefore held 11.9 million parameters — 99.9% of
the whole model — and the first loss value was 6.97 instead of the ≈ 2.3 you
expect from a 10-class softmax at random initialisation.

The fix was `GlobalAveragePooling2D`, which collapses each feature map to one
number. The model became roughly 16× smaller and began to converge.

### exp-02 — the augmented-validation bug

The first working version used a single `ImageDataGenerator` for both the
training and the validation sets. Validation accuracy therefore measured the
model on randomly rotated, zoomed and re-lit images, and swung from epoch to
epoch for reasons that had nothing to do with learning.

Two generators fixed it: `train_datagen` augments, `valid_datagen` only
rescales. The same `valid_datagen` is reused for the test set.

### exp-03 — the imbalance problem

With the pipeline correct, the remaining issue was the data: 1,764 healthy
images against 337 bacterial panicle blight images, a ratio of 5.2×. An
unweighted loss is dominated by the common classes, which are exactly the ones a
farmer needs least help with.

### exp-04 — the accepted run

Class weights `n_samples / (n_classes × class_count)`, from 0.59 for `normal`
to 3.09 for `bacterial_panicle_blight`.

| Metric | Value |
| --- | ---: |
| Test accuracy | 0.8316 |
| Macro F1 | 0.8228 |
| Weighted F1 | 0.8349 |
| Best validation accuracy | 0.8527 (epoch 29) |
| Best validation loss | 0.4689 (epoch 29) |

The three rarest classes score 0.848–0.869 F1, all above the macro average of
0.823 — the weighting worked.

## Hyperparameter schedule inside exp-04

`ReduceLROnPlateau` changed the learning rate four times during the run. This is
tuning that happened *inside* one run rather than across runs, and it is visible
in the accuracy curve:

| Epoch | Learning rate | Validation accuracy after the change |
| ---: | ---: | ---: |
| 1 | 1e-3 | 0.163 |
| 7 | 5e-4 | 0.477 |
| 17 | 2.5e-4 | 0.696 |
| 26 | 1.25e-4 | 0.833 |

Each drop is followed by a clear jump.

## Open item

`EarlyStopping` (patience 5 on `val_loss`) never triggered. The best validation
loss arrived at **epoch 29 of 30**, so training ended on the epoch limit while
both curves were still improving. The next run should raise the epoch limit
before anything else is changed — it is the cheapest available gain.

## Logging a new run

```python
from experiments.track import log_run

history = cnn.fit(...)

log_run(
    run_id="exp-05",
    history=history,
    config={
        "architecture": "6 conv blocks + GAP + Dense(128) + Dropout(0.5)",
        "generators": "separate train / valid generators",
        "class_weights": "yes",
        "params": cnn.count_params(),
        "epochs_planned": 60,
    },
    test_metrics={
        "test_accuracy": 0.0,
        "macro_f1": 0.0,
        "weighted_f1": 0.0,
    },
    outcome="raised the epoch limit to 60 after exp-04 hit the limit while still improving",
    evidence="notebook cells 50, 54, 56",
)
```
