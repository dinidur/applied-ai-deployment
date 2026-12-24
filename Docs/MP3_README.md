# Paddy Doctor — Paddy Disease Classification

A convolutional neural network that classifies rice (*Oryza sativa*) leaf images
into ten categories — nine diseases and a healthy leaf — served through a Flask
inference API and a single-page Gradio web interface.

The model is a CNN built and trained from scratch in Keras. No pretrained
backbone, no transfer learning.

| | |
| --- | --- |
| **Test accuracy** | 0.832 |
| **Macro F1** | 0.823 |
| **Weighted F1** | 0.835 |
| **Parameters** | 720,714 (2.75 MB) |
| **Input** | 224 × 224 RGB |
| **Classes** | 10 |

---

## Problem

Paddy cultivation needs constant supervision: several diseases and pests can cut
yield by up to 70%. Diagnosis normally requires a crop protection expert, and
experts are scarce, so manual inspection is slow and expensive. This project
automates the first step — identifying which disease a leaf shows — so a farmer
or field officer can get an answer from a phone photo in under a second.

The output is decision support, not a diagnosis. Treatment decisions should
still go through a local agricultural extension officer.

## Dataset

[Paddy Doctor — Kaggle competition](https://www.kaggle.com/competitions/paddy-disease-classification)

- 10,407 labelled training images across 10 classes
- 3,469 unlabelled competition test images
- Per-image metadata: `variety` and `age` (not used by the current model)

Class distribution is imbalanced by a factor of **5.2×**:

| Class | Images | | Class | Images |
| --- | ---: | --- | --- | ---: |
| normal | 1,764 | | brown_spot | 965 |
| blast | 1,738 | | downy_mildew | 620 |
| hispa | 1,594 | | bacterial_leaf_blight | 479 |
| dead_heart | 1,442 | | bacterial_leaf_streak | 380 |
| tungro | 1,088 | | bacterial_panicle_blight | 337 |

The dataset is **not committed to this repository**. Download it into
`dataset/` so the layout is:

```
dataset/
├── train.csv
├── sample_submission.csv
├── train_images/<label>/<image_id>.jpg
└── test_images/
```

## Repository layout

```
.
├── Script/
│   ├── paddy-disease-classific.ipynb   # EDA → training → evaluation
│   └── best_cnn.keras                  # best checkpoint (epoch 29)
├── Backend/
│   ├── app.py                          # Flask inference API
│   └── cnn_model.pkl                   # pickled model served by the API
├── Frontend/                           # PaddyScan — Gradio UI (see its own README)
├── dataset/                            # Kaggle data (not tracked)
├── Docs/
├── requirenment.txt                    # training + backend dependencies
└── uv.lock
```

## Method

### Splitting

The Kaggle `test_images/` folder has no labels, so it cannot serve as a
validation or test set. All three splits are carved out of the labelled training
data instead, stratified so every class keeps its proportion:

| Split | Images | Share |
| --- | ---: | ---: |
| Train | 7,284 | 70% |
| Validation | 1,561 | 15% |
| Test | 1,562 | 15% |

The test split is untouched until the final evaluation. Every number in the
Results section comes from it — not from the validation set, which was already
consumed by early stopping and checkpoint selection.

### Augmentation

Two generators, not one. Only the training generator augments; validation and
test are rescaled only, so validation accuracy measures the model rather than
the noise.

| Transform | Setting |
| --- | --- |
| Rescale | 1/255 (all splits) |
| Rotation | ±45° |
| Shear / Zoom | 0.2 / 0.2 |
| Width / Height shift | 0.1 / 0.1 |
| Brightness | 0.8 – 1.2 |
| Flips | horizontal + vertical |
| Fill mode | reflect |

### Class weights

Weights are `n_samples / (n_classes × class_count)`, ranging from 0.59
(`normal`) to 3.09 (`bacterial_panicle_blight`). Without them the loss is
dominated by the common classes — which are exactly the ones a farmer needs the
least help with.

### Architecture

Six convolution blocks, each `Conv2D(3×3, padding='same') → BatchNormalization →
MaxPool2D(2)`, with filter widths **32 → 64 → 128 → 128 → 128 → 256**, followed
by:

```
GlobalAveragePooling2D
Dense(128, relu)
Dropout(0.5)
Dense(10, softmax)
```

`GlobalAveragePooling2D` is doing real work here. An earlier version used
`Flatten()` after two conv blocks, which produced 93,312 features and put
**11.9 M parameters** — 99.9% of the model — into a single Dense layer. That is
what made the starting loss 6.97 instead of ~2.3. Global average pooling brings
the whole model down to 720 K parameters.

### Training

| Setting | Value |
| --- | --- |
| Optimizer | Adam, initial LR 1e-3 |
| Loss | categorical crossentropy |
| Batch size | 32 |
| Epochs | 30 (best: epoch 29) |
| Seed | 42 |

Callbacks: `ModelCheckpoint` on `val_accuracy`, `EarlyStopping` on `val_loss`
(patience 5, restore best weights), `ReduceLROnPlateau` (factor 0.5, patience 3).
The learning rate stepped down 1e-3 → 5e-4 → 2.5e-4 → 1.25e-4, and each drop was
followed by a clear jump in validation accuracy — 0.44 → 0.48 → 0.70 → 0.83.
Best validation accuracy was **0.853** at epoch 29. Roughly 215 s per epoch on
CPU.

## Results

Held-out test set, 1,562 images:

```
accuracy    : 0.8316
macro F1    : 0.8228
weighted F1 : 0.8349
```

Macro F1 is the number that matters, not accuracy — with this much imbalance a
model can look strong on accuracy while failing on the rare diseases.

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| bacterial_leaf_blight | 0.838 | 0.861 | 0.849 | 72 |
| bacterial_leaf_streak | 0.815 | 0.930 | 0.869 | 57 |
| bacterial_panicle_blight | 0.857 | 0.840 | 0.848 | 50 |
| blast | 0.838 | 0.770 | 0.802 | 261 |
| brown_spot | 0.872 | 0.655 | 0.748 | 145 |
| dead_heart | 0.950 | 0.968 | 0.959 | 217 |
| downy_mildew | 0.486 | 0.903 | 0.632 | 93 |
| hispa | 0.894 | 0.745 | 0.813 | 239 |
| normal | 0.908 | 0.928 | 0.918 | 265 |
| tungro | 0.795 | 0.785 | 0.790 | 163 |

### What the errors look like

- **`downy_mildew` is over-predicted.** Recall 0.903 but precision 0.486 — the
  model reaches for this class too readily and drags other classes down with it.
  The largest single off-diagonal cell in the confusion matrix is
  **blast → downy_mildew, 33 images**.
- **`brown_spot` recall is the weakest at 0.655** — roughly a third of brown spot
  leaves are missed.
- **`dead_heart` and `normal` are close to solved** (F1 0.959 and 0.918); their
  visual signature is distinct enough that the small CNN separates them cleanly.

### Known limitations

- Trained from scratch on ~7 K images. A fine-tuned EfficientNet or ResNet
  backbone would very likely pass 0.95 accuracy on the same data.
- `variety` and `age` metadata are available in `train.csv` but unused — they
  carry real signal, since some diseases are varietal.
- Images are a curated dataset; field photos with mixed backgrounds, shade and
  motion blur are harder than anything seen in training.
- The model is pickled (`cnn_model.pkl`) rather than saved as `.keras` for the
  API. `best_cnn.keras` is the portable copy and should be preferred for
  anything beyond local use.

## Running the project

Python **3.12**. The lockfile is `uv.lock`, so [uv](https://docs.astral.sh/uv/)
is the intended installer.

```bash
uv sync
# or:
pip install -r requirenment.txt
```

`scikit-learn` is pinned to **1.6.1** on purpose: 1.7+ ships unsigned `.pyd`
files that Windows Smart App Control blocks with
`DLL load failed while importing _middle_term_computer`.

### 1 — Train (optional)

Open `Script/paddy-disease-classific.ipynb` and run it end to end. Set `IMG_PATH`
at the top to your `dataset/` folder. It writes `best_cnn.keras` and
`cnn_model.pkl`.

### 2 — Backend

```bash
cd Backend
python app.py        # http://127.0.0.1:5000
```

| Endpoint | Method | Body | Returns |
| --- | --- | --- | --- |
| `/` | GET | — | health string |
| `/predict` | POST | multipart `file` = image | `predicted_class`, `confidence`, `probabilities` |

```bash
curl -F "file=@leaf.jpg" http://127.0.0.1:5000/predict
```

```json
{
  "predicted_class": "brown_spot",
  "confidence": 0.91,
  "probabilities": { "bacterial_leaf_blight": 0.002, "...": 0.0 }
}
```

### 3 — Frontend

```bash
pip install -r Frontend/requirements.txt
python Frontend/app.py    # http://127.0.0.1:7860
```

**PaddyScan** is a single-page Gradio interface: drag-and-drop single image with
a confidence meter, ranked top 3, all ten probabilities and reference notes for
the leading class; batch scoring with a per-class tally and CSV export; and a
low-confidence guard that asks for a re-shoot instead of presenting a weak guess
as fact. It holds no model weights — every prediction is a call to the Flask
service, so the backend must be running first.

Configuration is entirely through environment variables — see
[`Frontend/README.md`](Frontend/README.md).

## Contract to keep in sync

Three files hold the same class list and input size. If one changes, all three
change:

| File | Holds |
| --- | --- |
| `Script/paddy-disease-classific.ipynb` | `CLASSES` (sorted from `train.csv`), `IMG_SIZE` |
| `Backend/app.py` | `CLASSES`, `IMG_SIZE` |
| `Frontend/config.py` | `CLASSES`, `INPUT_SIZE` |

Class order is alphabetical and must match `flow_from_dataframe`'s
`class_indices`, or every label is silently scrambled.

## Next steps

1. Fine-tune a pretrained backbone (EfficientNetB0 / ResNet50) as a baseline to
   beat 0.83.
2. Add `variety` and `age` as a second input branch.
3. Test-time augmentation and a confusion-aware loss for the
   blast / downy_mildew pair.
4. Grad-CAM overlays in the UI so a user can see which part of the leaf drove
   the call.
