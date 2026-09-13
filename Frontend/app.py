"""PaddyScan — Gradio frontend for the paddy disease classification model.

A single-page interface that posts images to the Flask inference service in
../Backend and presents the returned class distribution with field notes.

Run:
    python Frontend/app.py

Environment overrides (see config.py):
    PADDY_API_URL, PADDY_HOST, PADDY_PORT, PADDY_DATASET_DIR
"""

from __future__ import annotations

import csv
import inspect
import random
import tempfile
from collections import Counter
from pathlib import Path

import gradio as gr

import config
import render
from api_client import BackendError, health, predict
from disease_info import info_for, short
from theme import build_theme

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BATCH_HEADERS = ["File", "Prediction", "Type", "Confidence", "Runner-up", "Runner-up %"]


# ==========================================================================
# Data helpers
# ==========================================================================
def gather_examples() -> list[tuple[str, str]]:
    """One sample image per class from the training set, if it is available."""
    if not config.DATASET_DIR.is_dir():
        return []

    examples: list[tuple[str, str]] = []
    rng = random.Random(7)  # fixed seed, so the sample strip is stable on reload
    for class_id in config.CLASSES:
        folder = config.DATASET_DIR / class_id
        if not folder.is_dir():
            continue
        candidates = [
            p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES
        ]
        if candidates:
            examples.append((str(rng.choice(candidates[:40])), short(class_id)))
    return examples


EXAMPLES = gather_examples()


def make(component, **kwargs):
    """Instantiate a Gradio component, dropping kwargs this version dropped.

    Gradio renames and retires component arguments between major versions
    (Gallery lost `show_download_button` in 6.x, Dataframe renamed
    `col_count`). Filtering against the live signature keeps this file working
    on Gradio 4, 5 and 6 without a version check.
    """
    try:
        allowed = set(inspect.signature(component.__init__).parameters)
    except (TypeError, ValueError):
        return component(**kwargs)
    if "kwargs" in allowed:  # signature is open, pass everything through
        return component(**kwargs)
    return component(**{k: v for k, v in kwargs.items() if k in allowed})


def read_css() -> str:
    try:
        return config.STYLES_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""


def topbar_html(is_up: bool | None = None, detail: str = "Checking…") -> str:
    status = render.status_html(bool(is_up), detail)
    return (
        '<div class="ps-topbar">'
        '<div class="ps-shell"><div class="ps-topbar__inner">'
        + render.brand_html()
        + '<nav class="ps-nav">'
        '<a href="#analyse">Analyse</a>'
        '<a href="#classes">Classes</a>'
        '<a href="#pipeline">Pipeline</a>'
        "</nav>"
        + status
        + "</div></div></div>"
    )


# ==========================================================================
# Event handlers
# ==========================================================================
def refresh_topbar() -> str:
    is_up, detail = health()
    return topbar_html(is_up, detail)


def show_busy() -> str:
    return render.busy_state()


def analyse(image_path: str | None) -> str:
    if not image_path:
        return render.error_html(
            "No image selected",
            "Upload a paddy leaf photograph or choose one of the sample images first.",
        )
    try:
        prediction = predict(image_path)
    except BackendError as exc:
        return render.error_html("Analysis failed", str(exc))
    except Exception as exc:  # defensive: never leave the panel blank
        return render.error_html("Unexpected error", f"{type(exc).__name__}: {exc}")

    return render.result_html(prediction, Path(image_path).name)


def reset() -> tuple[None, str]:
    return None, render.empty_state()


def pick_example(event: gr.SelectData) -> str | None:
    """Load the clicked sample image into the upload component."""
    if event.index is None or not EXAMPLES:
        return None
    try:
        return EXAMPLES[int(event.index)][0]
    except (ValueError, TypeError, IndexError):
        return None


def run_batch(files: list[str] | None):
    if not files:
        return render.batch_summary_html(0, 0, {}), [], gr.update(visible=False)

    selected = files[: config.MAX_BATCH_FILES]
    rows: list[list[str]] = []
    tally: Counter = Counter()
    failed = 0

    for path_str in selected:
        name = Path(path_str).name
        try:
            prediction = predict(path_str)
        except Exception as exc:  # report per-file, never abort the batch
            failed += 1
            rows.append([name, "Failed", "", "", str(exc)[:70], ""])
            continue

        ranked = prediction.ranked
        top_id, top_p = ranked[0]
        second_id, second_p = ranked[1] if len(ranked) > 1 else ("", 0.0)
        meta = info_for(top_id)
        tally[top_id] += 1
        rows.append(
            [
                name,
                meta["label"],
                meta["kind"],
                f"{top_p * 100:.1f}%",
                info_for(second_id)["label"] if second_id else "",
                f"{second_p * 100:.1f}%" if second_id else "",
            ]
        )

    csv_path = Path(tempfile.gettempdir()) / "paddyscan_batch_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(BATCH_HEADERS)
        writer.writerows(rows)

    summary = render.batch_summary_html(len(selected), failed, dict(tally))
    return summary, rows, gr.update(value=str(csv_path), visible=True)


def clear_batch():
    return None, render.batch_summary_html(0, 0, {}), [], gr.update(visible=False)


# ==========================================================================
# Interface
# ==========================================================================
def build_app() -> gr.Blocks:
    with gr.Blocks(
        theme=build_theme(),
        css=read_css(),
        title=f"{config.APP_NAME} · {config.APP_TAGLINE}",
        analytics_enabled=False,
        fill_width=True,
    ) as demo:

        # ---------------- Sticky top bar ----------------
        topbar = gr.HTML(topbar_html(), elem_classes=["ps-bare", "ps-topbar-wrap"])

        # ---------------- Hero ----------------
        gr.HTML(
            f'<div class="ps-shell">{render.hero_html()}</div>',
            elem_classes=["ps-bare"],
        )

        # ---------------- Workbench ----------------
        with gr.Column(elem_classes=["ps-bare", "ps-band", "ps-band--rule"]):
            gr.HTML(
                '<div class="ps-shell" id="analyse"><section class="ps-work-head">'
                '<div class="ps-section__head">'
                '<div><p class="ps-eyebrow">Inference</p>'
                '<h2 class="ps-section__title">Analyse a leaf sample</h2></div>'
                '<p class="ps-section__lead">One image at a time for a full '
                "diagnostic read-out, or switch to batch mode to score a whole "
                "field walk and export the table.</p>"
                "</div></section></div>",
                elem_classes=["ps-bare"],
            )

            with gr.Column(elem_classes=["ps-bare", "ps-shell", "ps-tabs"]):
                with gr.Tabs():
                    # ---------- Single image ----------
                    with gr.Tab("Single image"):
                        with gr.Row(equal_height=False, elem_classes=["ps-bare"]):
                            with gr.Column(
                                scale=5, min_width=300, elem_classes=["ps-bare"]
                            ):
                                with gr.Column(
                                    elem_classes=["ps-panel", "ps-panel--input"]
                                ):
                                    gr.HTML(
                                        '<div class="ps-panel__head">'
                                        '<span class="ps-panel__step">01</span>'
                                        '<h3 class="ps-panel__title">Leaf image</h3></div>'
                                        '<p class="ps-panel__hint">A single leaf, plain '
                                        "background, even daylight. JPG or PNG.</p>",
                                        elem_classes=["ps-bare"],
                                    )
                                    image_in = make(
                                        gr.Image,
                                        label="",
                                        show_label=False,
                                        type="filepath",
                                        sources=["upload", "clipboard"],
                                        height=286,
                                        elem_classes=["ps-drop"],
                                    )
                                    with gr.Row(elem_classes=["ps-bare", "ps-actions"]):
                                        run_btn = gr.Button(
                                            "Run analysis",
                                            variant="primary",
                                            scale=2,
                                            elem_classes=["ps-btn"],
                                        )
                                        reset_btn = gr.Button(
                                            "Reset",
                                            variant="secondary",
                                            scale=1,
                                            elem_classes=["ps-btn"],
                                        )

                            with gr.Column(
                                scale=7, min_width=340, elem_classes=["ps-bare"]
                            ):
                                with gr.Column(elem_classes=["ps-panel"]):
                                    gr.HTML(
                                        '<div class="ps-panel__head">'
                                        '<span class="ps-panel__step">02</span>'
                                        '<h3 class="ps-panel__title">Diagnostic '
                                        "read-out</h3></div>",
                                        elem_classes=["ps-bare"],
                                    )
                                    result = gr.HTML(
                                        render.empty_state(), elem_classes=["ps-bare"]
                                    )

                        # Sample strip spans the full width so all ten classes
                        # fit on one readable row at desktop sizes.
                        if EXAMPLES:
                            with gr.Column(
                                elem_classes=["ps-panel", "ps-samples"]
                            ):
                                gr.HTML(
                                    '<div class="ps-panel__head">'
                                    '<span class="ps-panel__step">03</span>'
                                    '<h3 class="ps-panel__title">Sample images</h3></div>'
                                    '<p class="ps-panel__hint">One image per class from '
                                    "the training set. Click any thumbnail to load and "
                                    "score it immediately.</p>",
                                    elem_classes=["ps-bare"],
                                )
                                gallery = make(
                                    gr.Gallery,
                                    value=EXAMPLES,
                                    label="",
                                    show_label=False,
                                    columns=10,
                                    height="auto",
                                    object_fit="cover",
                                    allow_preview=False,
                                    show_download_button=False,
                                    show_share_button=False,
                                    show_fullscreen_button=False,
                                    elem_classes=["ps-gallery"],
                                )
                        else:
                            gallery = None
                            with gr.Column(
                                elem_classes=["ps-panel", "ps-samples"]
                            ):
                                gr.HTML(
                                    '<div class="ps-panel__head">'
                                    '<span class="ps-panel__step">03</span>'
                                    '<h3 class="ps-panel__title">Sample images</h3></div>'
                                    '<p class="ps-panel__hint">No dataset folder was '
                                    "found, so the sample strip is hidden. Point "
                                    "<code>PADDY_DATASET_DIR</code> at "
                                    "<code>dataset/train_images</code> to enable it.</p>",
                                    elem_classes=["ps-bare"],
                                )

                    # ---------- Batch ----------
                    with gr.Tab("Batch"):
                        with gr.Column(elem_classes=["ps-panel"]):
                            gr.HTML(
                                '<div class="ps-panel__head">'
                                '<span class="ps-panel__step">01</span>'
                                '<h3 class="ps-panel__title">Scouting batch</h3></div>'
                                '<p class="ps-panel__hint">Add up to '
                                f"{config.MAX_BATCH_FILES} images from one field walk. "
                                "Each is scored independently and the table can be "
                                "exported as CSV.</p>",
                                elem_classes=["ps-bare"],
                            )
                            batch_in = make(
                                gr.File,
                                label="",
                                show_label=False,
                                file_count="multiple",
                                file_types=["image"],
                                type="filepath",
                                height=168,
                                elem_classes=["ps-drop"],
                            )
                            with gr.Row(elem_classes=["ps-bare", "ps-actions"]):
                                batch_btn = gr.Button(
                                    "Run batch",
                                    variant="primary",
                                    scale=2,
                                    elem_classes=["ps-btn"],
                                )
                                batch_clear = gr.Button(
                                    "Clear",
                                    variant="secondary",
                                    scale=1,
                                    elem_classes=["ps-btn"],
                                )

                            gr.HTML(
                                '<p class="ps-subhead">Results</p>',
                                elem_classes=["ps-bare"],
                            )
                            batch_summary = gr.HTML(
                                render.batch_summary_html(0, 0, {}),
                                elem_classes=["ps-bare"],
                            )
                            df_count = (
                                {"column_count": (len(BATCH_HEADERS), "fixed")}
                                if "column_count"
                                in inspect.signature(gr.Dataframe.__init__).parameters
                                else {"col_count": (len(BATCH_HEADERS), "fixed")}
                            )
                            batch_table = make(
                                gr.Dataframe,
                                headers=BATCH_HEADERS,
                                datatype=["str"] * len(BATCH_HEADERS),
                                value=[],
                                wrap=True,
                                interactive=False,
                                elem_classes=["ps-table"],
                                **df_count,
                            )
                            batch_download = make(
                                gr.DownloadButton,
                                label="Download results (CSV)",
                                visible=False,
                                elem_classes=["ps-btn"],
                            )

                gr.HTML(
                    '<div style="height:clamp(10px,2vw,20px)"></div>',
                    elem_classes=["ps-bare"],
                )

        # ---------------- Reference sections ----------------
        with gr.Column(elem_classes=["ps-bare", "ps-band", "ps-band--rule"]):
            gr.HTML(
                f'<div class="ps-shell">{render.class_grid_html()}</div>',
                elem_classes=["ps-bare"],
            )

        with gr.Column(elem_classes=["ps-bare", "ps-band", "ps-band--rule"]):
            gr.HTML(
                f'<div class="ps-shell">{render.pipeline_html()}</div>',
                elem_classes=["ps-bare"],
            )

        gr.HTML(
            f'<div class="ps-shell">{render.footer_html()}</div>',
            elem_classes=["ps-bare"],
        )

        # ---------------- Wiring ----------------
        run_btn.click(show_busy, outputs=result, queue=False).then(
            analyse, inputs=image_in, outputs=result
        )
        image_in.upload(show_busy, outputs=result, queue=False).then(
            analyse, inputs=image_in, outputs=result
        )
        reset_btn.click(reset, outputs=[image_in, result], queue=False)

        if gallery is not None:
            gallery.select(pick_example, outputs=image_in, queue=False).then(
                show_busy, outputs=result, queue=False
            ).then(analyse, inputs=image_in, outputs=result)

        batch_btn.click(
            run_batch,
            inputs=batch_in,
            outputs=[batch_summary, batch_table, batch_download],
        )
        batch_clear.click(
            clear_batch,
            outputs=[batch_in, batch_summary, batch_table, batch_download],
            queue=False,
        )

        demo.load(refresh_topbar, outputs=topbar, queue=False)

    return demo


if __name__ == "__main__":
    allowed = [str(config.DATASET_DIR)] if config.DATASET_DIR.is_dir() else []

    print(f"{config.APP_NAME} frontend → backend at {config.API_URL}")
    up, why = health()
    print(f"  backend check: {'OK' if up else 'UNAVAILABLE'} — {why}")
    if not up:
        print("  start it with:  python Backend/app.py")
    print(f"  sample images : {len(EXAMPLES)} found")

    demo = build_app()
    launch_kwargs = {
        "server_name": config.SERVER_NAME,
        "server_port": config.SERVER_PORT,
        "share": config.SHARE,
        "allowed_paths": allowed,
        "show_api": False,
    }
    supported = set(inspect.signature(demo.launch).parameters)
    demo.launch(**{k: v for k, v in launch_kwargs.items() if k in supported})
