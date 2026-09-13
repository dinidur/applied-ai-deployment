# PaddyScan — Frontend

Single-page Gradio interface for the paddy disease classification model. It
holds no model weights: every prediction is a `POST /predict` call to the Flask
service in [`../Backend`](../Backend/app.py).

## Run

Two processes, two terminals.

**1. Backend** (must be started first — it loads the model):

```bash
cd Backend
python app.py          # serves http://127.0.0.1:5000
```

**2. Frontend:**

```bash
pip install -r Frontend/requirements.txt
python Frontend/app.py # serves http://127.0.0.1:7860
```

The header shows a live **Backend online / offline** pill so you can tell the
two apart at a glance if something is not responding.

## Configuration

Every setting is an environment variable with a sane default — nothing needs
editing to run locally.

| Variable             | Default                 | Purpose                                   |
| -------------------- | ----------------------- | ----------------------------------------- |
| `PADDY_API_URL`      | `http://127.0.0.1:5000` | Base URL of the Flask inference service   |
| `PADDY_API_TIMEOUT`  | `30`                    | Per-request timeout, seconds              |
| `PADDY_HOST`         | `127.0.0.1`             | Bind address (`0.0.0.0` to expose on LAN) |
| `PADDY_PORT`         | `7860`                  | Frontend port                             |
| `PADDY_DATASET_DIR`  | `../dataset/train_images` | Source of the sample image strip        |
| `PADDY_LOW_CONFIDENCE` | `0.55`                | Below this top-1 score, show a caution    |
| `PADDY_MAX_BATCH`    | `24`                    | Cap on images per batch run               |
| `PADDY_SHARE`        | `false`                 | `true` for a temporary public Gradio link |
| `APP_NAME`           | `PaddyScan`             | Wordmark in the header and footer         |

Example — point the UI at a backend on another machine:

```bash
PADDY_API_URL=http://192.168.1.40:5000 python Frontend/app.py
```

## Files

| File               | Responsibility                                              |
| ------------------ | ----------------------------------------------------------- |
| `app.py`           | Layout and event wiring only                                 |
| `config.py`        | All settings and the class/​input-size contract               |
| `api_client.py`    | HTTP client for the Flask service, typed `Prediction` result |
| `disease_info.py`  | Reference notes for the ten classes                          |
| `render.py`        | HTML builders for the result panel and static sections       |
| `theme.py`         | Gradio theme tokens                                          |
| `styles.css`       | Design system for the hand-built markup                      |

`config.py` and `theme.py` are the two files worth touching first: the first
changes behaviour, the second changes the palette. `CLASSES` and `INPUT_SIZE`
in `config.py` must stay in sync with the backend and the training notebook.

## What the page does

- **Single image** — drag in or pick a sample, get the primary classification
  with a confidence meter, ranked top 3, all ten probabilities, and symptom /
  cause / management notes for the leading class.
- **Batch** — score a whole field walk, see a per-class tally, export CSV.
- **Low-confidence guard** — when the top score falls under
  `PADDY_LOW_CONFIDENCE`, the panel asks the user to re-shoot or compare the
  next candidates instead of presenting a weak guess as fact.

## Design notes

- Warm off-white canvas, one deep-green accent, terracotta and brick reserved
  for caution and error states only.
- Depth comes from 1px hairlines, not drop shadows.
- Inter for text, IBM Plex Mono for numbers, labels and Latin binomials.
- Fully responsive: the two-column workbench stacks below ~980px, the stat
  strip goes 4 → 2 → 1 column, and the layout holds at 400px wide.
- `prefers-reduced-motion` respected; keyboard focus rings on every
  interactive element.

## Caveat

Model output is decision support, not a diagnosis. The reference notes are
generic — varietal resistance, local pathogen races and approved chemistries
differ by country, so the UI consistently points back to a local agricultural
extension officer before any treatment decision.
