"""HTML builders for the result panel and the static page sections.

All markup is produced here so that app.py stays a layout file. Every class
name is prefixed `ps-` to keep it clear of Gradio's own styles.
"""

from __future__ import annotations

from html import escape

import config
from api_client import Prediction
from disease_info import DISEASE_INFO, info_for

# --------------------------------------------------------------------------
# Icons — 1.5px stroke, currentColor, so they inherit text colour
# --------------------------------------------------------------------------
_SVG = (
    '<svg class="ps-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" '
    'aria-hidden="true">{paths}</svg>'
)

ICONS = {
    "leaf": _SVG.format(
        paths='<path d="M11 20A7 7 0 0 1 4 13c0-5 4-9 16-9 0 12-4 16-9 16Z"/>'
        '<path d="M4 20c2-6 6-9 12-11"/>'
    ),
    "scan": _SVG.format(
        paths='<path d="M3 8V5a2 2 0 0 1 2-2h3"/><path d="M16 3h3a2 2 0 0 1 2 2v3"/>'
        '<path d="M21 16v3a2 2 0 0 1-2 2h-3"/><path d="M8 21H5a2 2 0 0 1-2-2v-3"/>'
        '<path d="M3 12h18"/>'
    ),
    "alert": _SVG.format(
        paths='<path d="M12 9v4"/><path d="M12 17h.01"/>'
        '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/>'
    ),
    "droplet": _SVG.format(
        paths='<path d="M12 22a7 7 0 0 0 7-7c0-5-7-13-7-13S5 10 5 15a7 7 0 0 0 7 7Z"/>'
    ),
    "shield": _SVG.format(
        paths='<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "chart": _SVG.format(
        paths='<path d="M3 21h18"/><rect x="5" y="11" width="3.5" height="7" rx="1"/>'
        '<rect x="10.25" y="7" width="3.5" height="11" rx="1"/>'
        '<rect x="15.5" y="13" width="3.5" height="5" rx="1"/>'
    ),
    "upload": _SVG.format(
        paths='<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<path d="m7 9 5-5 5 5"/><path d="M12 4v12"/>'
    ),
    "cpu": _SVG.format(
        paths='<rect x="6" y="6" width="12" height="12" rx="2"/>'
        '<path d="M10 2v4M14 2v4M10 18v4M14 18v4M2 10h4M2 14h4M18 10h4M18 14h4"/>'
    ),
    "check": _SVG.format(paths='<path d="m4 12.5 5 5L20 6.5"/>'),
    "bug": _SVG.format(
        paths='<path d="M8 4a4 4 0 0 1 8 0"/><rect x="7" y="8" width="10" height="12" rx="5"/>'
        '<path d="M7 12H3M21 12h-4M7.5 17 4 19M16.5 17 20 19M7.5 9 4 7M16.5 9 20 7"/>'
    ),
    "virus": _SVG.format(
        paths='<circle cx="12" cy="12" r="5"/>'
        '<path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5 19 19M19 5l-1.5 1.5M6.5 17.5 5 19"/>'
    ),
}

_KIND_ICON = {
    "Bacterial": "droplet",
    "Fungal": "leaf",
    "Viral": "virus",
    "Insect pest": "bug",
    "Healthy": "check",
}

_SEVERITY_TONE = {"High": "high", "Moderate": "mid", "Low": "low"}


def _tone_for(confidence: float) -> str:
    if confidence >= 0.80:
        return "strong"
    if confidence >= config.LOW_CONFIDENCE_THRESHOLD:
        return "fair"
    return "weak"


def _confidence_word(confidence: float) -> str:
    return {"strong": "High", "fair": "Moderate", "weak": "Low"}[_tone_for(confidence)]


def _pct(value: float) -> str:
    return f"{value * 100:.1f}"


# --------------------------------------------------------------------------
# Small fragments
# --------------------------------------------------------------------------
def status_html(is_up: bool, detail: str) -> str:
    state = "up" if is_up else "down"
    label = "Backend online" if is_up else "Backend offline"
    return (
        f'<div class="ps-status ps-status--{state}" title="{escape(detail)} · {escape(config.API_URL)}">'
        f'<span class="ps-status__dot"></span>'
        f'<span class="ps-status__label">{label}</span></div>'
    )


def empty_state() -> str:
    return (
        '<div class="ps-empty">'
        f'<span class="ps-empty__icon">{ICONS["scan"]}</span>'
        '<p class="ps-empty__title">No analysis yet</p>'
        '<p class="ps-empty__text">Upload a paddy leaf photograph or pick one of the '
        'sample images, then run the analysis. Results appear here.</p>'
        "</div>"
    )


def busy_state() -> str:
    return (
        '<div class="ps-empty ps-empty--busy">'
        '<span class="ps-spinner" aria-hidden="true"></span>'
        '<p class="ps-empty__title">Analysing image</p>'
        '<p class="ps-empty__text">Sending the image to the inference service '
        "and waiting for the class probabilities.</p>"
        "</div>"
    )


def error_html(title: str, message: str) -> str:
    return (
        '<div class="ps-notice ps-notice--error">'
        f'<span class="ps-notice__icon">{ICONS["alert"]}</span>'
        "<div>"
        f'<p class="ps-notice__title">{escape(title)}</p>'
        f'<p class="ps-notice__text">{escape(message)}</p>'
        "</div></div>"
    )


def _bar_row(class_id: str, prob: float, *, rank: int, leading: bool) -> str:
    meta = info_for(class_id)
    width = max(prob * 100, 0.6)
    tone = "lead" if leading else "rest"
    return (
        f'<li class="ps-rank ps-rank--{tone}">'
        f'<span class="ps-rank__no">{rank}</span>'
        '<div class="ps-rank__body">'
        '<div class="ps-rank__top">'
        f'<span class="ps-rank__name">{escape(meta["label"])}</span>'
        f'<span class="ps-rank__pct">{_pct(prob)}%</span>'
        "</div>"
        '<div class="ps-rank__track">'
        f'<div class="ps-rank__fill" style="width:{width:.2f}%"></div>'
        "</div></div></li>"
    )


def _list_block(icon: str, title: str, items: list[str]) -> str:
    if not items:
        return ""
    rows = "".join(f"<li>{escape(item)}</li>" for item in items)
    return (
        '<article class="ps-card">'
        '<header class="ps-card__head">'
        f'<span class="ps-card__icon">{ICONS[icon]}</span>'
        f"<h4>{escape(title)}</h4></header>"
        f'<ul class="ps-card__list">{rows}</ul>'
        "</article>"
    )


# --------------------------------------------------------------------------
# Result panel
# --------------------------------------------------------------------------
def result_html(pred: Prediction, filename: str) -> str:
    meta = info_for(pred.predicted_class)
    ranked = pred.ranked
    tone = _tone_for(pred.confidence)
    kind = meta["kind"]
    kind_icon = ICONS[_KIND_ICON.get(kind, "leaf")]
    sev_tone = _SEVERITY_TONE.get(meta["severity"], "mid")

    top3 = "".join(
        _bar_row(cid, prob, rank=i + 1, leading=(i == 0))
        for i, (cid, prob) in enumerate(ranked[:3])
    )
    full = "".join(
        _bar_row(cid, prob, rank=i + 1, leading=(i == 0))
        for i, (cid, prob) in enumerate(ranked)
    )

    caution = ""
    if pred.confidence < config.LOW_CONFIDENCE_THRESHOLD:
        caution = (
            '<div class="ps-notice ps-notice--warn">'
            f'<span class="ps-notice__icon">{ICONS["alert"]}</span>'
            "<div>"
            '<p class="ps-notice__title">Low confidence — verify manually</p>'
            '<p class="ps-notice__text">The top class scored below '
            f"{config.LOW_CONFIDENCE_THRESHOLD * 100:.0f}%. Retake the photograph in "
            "even daylight with the leaf filling the frame, or compare the next "
            "ranked candidates before acting.</p>"
            "</div></div>"
        )

    cards = (
        _list_block("scan", "Field symptoms", meta["symptoms"])
        + _list_block("droplet", "Contributing conditions", meta["causes"])
        + _list_block("shield", "Management", meta["management"])
    )

    return f"""
<div class="ps-result">
  <div class="ps-result__head">
    <div>
      <p class="ps-eyebrow">Primary classification</p>
      <h3 class="ps-result__title">{escape(meta["label"])}</h3>
      <p class="ps-result__agent">{escape(meta["agent"])}</p>
    </div>
    <div class="ps-conf ps-conf--{tone}">
      <p class="ps-conf__value">{_pct(pred.confidence)}<span>%</span></p>
      <p class="ps-conf__label">{_confidence_word(pred.confidence)} confidence</p>
    </div>
  </div>

  <div class="ps-meter ps-meter--{tone}">
    <div class="ps-meter__fill" style="width:{max(pred.confidence * 100, 1):.2f}%"></div>
    <span class="ps-meter__tick" style="left:25%"></span>
    <span class="ps-meter__tick" style="left:50%"></span>
    <span class="ps-meter__tick" style="left:75%"></span>
  </div>

  <div class="ps-chips">
    <span class="ps-chip ps-chip--kind">{kind_icon}{escape(kind)}</span>
    <span class="ps-chip ps-chip--sev-{sev_tone}">Typical impact: {escape(meta["severity"])}</span>
    <span class="ps-chip ps-chip--file" title="{escape(filename)}">{escape(filename)}</span>
  </div>

  {caution}

  <p class="ps-summary">{escape(meta["summary"])}</p>

  <section class="ps-block">
    <div class="ps-block__head">
      <h4>Ranked candidates</h4>
      <span class="ps-block__meta">top 3 of {len(ranked)}</span>
    </div>
    <ol class="ps-ranks">{top3}</ol>
  </section>

  <details class="ps-disclosure">
    <summary><span>All {len(ranked)} class probabilities</span></summary>
    <ol class="ps-ranks ps-ranks--all">{full}</ol>
  </details>

  <section class="ps-block">
    <div class="ps-block__head"><h4>Reference notes</h4></div>
    <div class="ps-cards">{cards}</div>
  </section>

  <p class="ps-disclaimer">Model output is decision support, not a diagnosis.
  Confirm in the field and consult your local agricultural extension officer
  before any spray or treatment decision.</p>
</div>
"""


# --------------------------------------------------------------------------
# Static page sections
# --------------------------------------------------------------------------
def brand_html() -> str:
    return f"""
<div class="ps-brand">
  <span class="ps-brand__mark">{ICONS["leaf"]}</span>
  <span class="ps-brand__text">
    <span class="ps-brand__name">{escape(config.APP_NAME)}</span>
    <span class="ps-brand__tag">{escape(config.APP_TAGLINE)}</span>
  </span>
</div>
"""


def hero_html() -> str:
    stats = [
        ("10", "disease classes"),
        (f"{config.INPUT_SIZE[0]}&thinsp;×&thinsp;{config.INPUT_SIZE[1]}", "input resolution"),
        ("CNN", "TensorFlow / Keras"),
        ("REST", "Flask inference API"),
    ]
    stat_html = "".join(
        f'<div class="ps-stat"><span class="ps-stat__value">{value}</span>'
        f'<span class="ps-stat__label">{label}</span></div>'
        for value, label in stats
    )
    return f"""
<section class="ps-hero" id="overview">
  <p class="ps-eyebrow">Convolutional image classification</p>
  <h1 class="ps-hero__title">Identify paddy leaf disease<br>from a single photograph.</h1>
  <p class="ps-hero__lead">Upload a rice leaf image and the model returns a ranked
  set of the ten conditions in the Paddy Doctor taxonomy — bacterial, fungal and
  viral diseases plus two insect pests — with per-class probabilities and field
  reference notes for the leading candidate.</p>
  <div class="ps-stats">{stat_html}</div>
</section>
"""


def class_grid_html() -> str:
    cells = []
    for class_id in config.CLASSES:
        meta = DISEASE_INFO[class_id]
        icon = ICONS[_KIND_ICON.get(meta["kind"], "leaf")]
        sev_tone = _SEVERITY_TONE.get(meta["severity"], "mid")
        cells.append(
            '<li class="ps-class">'
            f'<span class="ps-class__icon ps-class__icon--{sev_tone}">{icon}</span>'
            "<div>"
            f'<p class="ps-class__name">{escape(meta["label"])}</p>'
            f'<p class="ps-class__agent">{escape(meta["agent"])}</p>'
            f'<p class="ps-class__kind">{escape(meta["kind"])}</p>'
            "</div></li>"
        )
    return f"""
<section class="ps-section" id="classes">
  <div class="ps-section__head">
    <div>
      <p class="ps-eyebrow">Label space</p>
      <h2 class="ps-section__title">What the model can recognise</h2>
    </div>
    <p class="ps-section__lead">Ten mutually exclusive classes. The model always
    returns a distribution over all ten, so a second or third candidate with a
    meaningful score is itself useful information.</p>
  </div>
  <ul class="ps-classes">{"".join(cells)}</ul>
</section>
"""


def pipeline_html() -> str:
    steps = [
        (
            "upload",
            "Capture",
            "Photograph one leaf against a plain background in even daylight, "
            "with the blade filling most of the frame.",
        ),
        (
            "cpu",
            "Preprocess & infer",
            f"The API converts to RGB, resizes to {config.INPUT_SIZE[0]}×{config.INPUT_SIZE[1]}, "
            "scales pixels to 0-1 and runs a forward pass through the CNN.",
        ),
        (
            "chart",
            "Interpret",
            "A softmax distribution over all ten classes, ranked, with reference "
            "notes and a caution flag when the top score is weak.",
        ),
    ]
    cells = "".join(
        f'<li class="ps-step"><span class="ps-step__n">{i + 1}</span>'
        f'<span class="ps-step__icon">{ICONS[icon]}</span>'
        f'<h3 class="ps-step__title">{escape(title)}</h3>'
        f'<p class="ps-step__text">{escape(text)}</p></li>'
        for i, (icon, title, text) in enumerate(steps)
    )
    return f"""
<section class="ps-section" id="pipeline">
  <div class="ps-section__head">
    <div>
      <p class="ps-eyebrow">Pipeline</p>
      <h2 class="ps-section__title">How a prediction is produced</h2>
    </div>
    <p class="ps-section__lead">The frontend holds no model weights. It posts the
    image to <code>POST /predict</code> on the Flask service, which owns the model
    and the preprocessing contract.</p>
  </div>
  <ol class="ps-steps">{cells}</ol>
</section>
"""


def footer_html() -> str:
    return f"""
<footer class="ps-footer">
  <div class="ps-footer__row">
    <div class="ps-footer__brand">
      <span class="ps-footer__name">{escape(config.APP_NAME)}</span>
      <span class="ps-footer__tag">{escape(config.APP_TAGLINE)}</span>
    </div>
    <p class="ps-footer__note">Research and extension support tool. Not a
    substitute for on-site agronomic assessment.</p>
  </div>
  <div class="ps-footer__meta">
    <span>Develop by - Dinidu Rukshan | Gradio frontend · Flask + TensorFlow backend</span>
    <span>Endpoint <code>{escape(config.API_URL)}/predict</code></span>
  </div>
</footer>
"""


def batch_summary_html(total: int, failed: int, tally: dict[str, int]) -> str:
    if total == 0:
        return (
            '<div class="ps-empty ps-empty--tight">'
            '<p class="ps-empty__text">Add up to '
            f"{config.MAX_BATCH_FILES} images, then run the batch.</p></div>"
        )
    ordered = sorted(tally.items(), key=lambda kv: kv[1], reverse=True)
    chips = "".join(
        f'<span class="ps-chip ps-chip--tally">{escape(info_for(cid)["label"])}'
        f"<b>{count}</b></span>"
        for cid, count in ordered
    )
    fail_chip = (
        f'<span class="ps-chip ps-chip--sev-high">Failed<b>{failed}</b></span>'
        if failed
        else ""
    )
    return (
        '<div class="ps-batch-summary">'
        f'<p class="ps-eyebrow">{total - failed} of {total} images classified</p>'
        f'<div class="ps-chips">{chips}{fail_chip}</div>'
        "</div>"
    )
