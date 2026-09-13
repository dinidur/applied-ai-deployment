"""Gradio theme for PaddyScan.

The design tokens live in two places on purpose: this file feeds Gradio's own
components (inputs, buttons, tabs) and styles.css feeds the hand-built markup.
Both read from the same palette constants below, so they cannot drift.
"""

from __future__ import annotations

import gradio as gr

# --------------------------------------------------------------------------
# Palette — warm off-white canvas, deep paddy green accent, terracotta warnings
# --------------------------------------------------------------------------
CANVAS = "#F5F6F2"
SURFACE = "#FFFFFF"
BORDER = "#E2E6DD"
BORDER_STRONG = "#CBD2C6"
INK = "#15191A"
INK_MUTED = "#59635D"
ACCENT = "#1F6F43"
ACCENT_DARK = "#164F31"
ACCENT_SOFT = "#EDF3EE"

FONT_STACK = ["Inter", "ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"]
MONO_STACK = ["IBM Plex Mono", "ui-monospace", "SFMono-Regular", "monospace"]


def build_theme() -> gr.themes.Base:
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.green,
        secondary_hue=gr.themes.colors.green,
        neutral_hue=gr.themes.colors.gray,
        radius_size=gr.themes.sizes.radius_sm,
        spacing_size=gr.themes.sizes.spacing_md,
        text_size=gr.themes.sizes.text_md,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    )
    # The design is committed to a single light palette, so every token is
    # mirrored onto its *_dark counterpart — a viewer in dark mode gets the
    # same intended design instead of a half-inverted mix.
    tokens: dict[str, str] = {
        # Surfaces
        "body_background_fill": CANVAS,
        "background_fill_primary": SURFACE,
        "background_fill_secondary": CANVAS,
        "block_background_fill": SURFACE,
        "panel_background_fill": SURFACE,
        "input_background_fill": SURFACE,
        "input_background_fill_focus": SURFACE,
        "input_background_fill_hover": SURFACE,
        "block_label_background_fill": SURFACE,
        "code_background_fill": CANVAS,
        # Text
        "body_text_color": INK,
        "body_text_color_subdued": INK_MUTED,
        "block_label_text_color": INK_MUTED,
        "block_title_text_color": INK,
        "block_info_text_color": INK_MUTED,
        "input_placeholder_color": "#9AA39D",
        # Borders and shape
        "border_color_primary": BORDER,
        "border_color_accent": ACCENT,
        "border_color_accent_subdued": "#CFE2D5",
        "block_border_color": BORDER,
        "panel_border_color": BORDER,
        "input_border_color": BORDER,
        "input_border_color_focus": ACCENT,
        "input_border_color_hover": BORDER_STRONG,
        "table_border_color": BORDER,
        "table_even_background_fill": CANVAS,
        "table_odd_background_fill": SURFACE,
        "table_text_color": INK,
        # Flat by design: depth comes from hairlines, not drop shadows
        "block_shadow": "none",
        "block_label_shadow": "none",
        "input_shadow": "none",
        "input_shadow_focus": f"0 0 0 3px {ACCENT_SOFT}",
        "button_primary_shadow": "none",
        "button_primary_shadow_hover": "none",
        "button_primary_shadow_active": "none",
        "button_secondary_shadow": "none",
        "button_secondary_shadow_hover": "none",
        "button_secondary_shadow_active": "none",
        # Buttons
        "button_primary_background_fill": ACCENT,
        "button_primary_background_fill_hover": ACCENT_DARK,
        "button_primary_text_color": "#FFFFFF",
        "button_primary_text_color_hover": "#FFFFFF",
        "button_primary_border_color": ACCENT,
        "button_primary_border_color_hover": ACCENT_DARK,
        "button_secondary_background_fill": SURFACE,
        "button_secondary_background_fill_hover": ACCENT_SOFT,
        "button_secondary_text_color": INK,
        "button_secondary_text_color_hover": ACCENT_DARK,
        "button_secondary_border_color": BORDER_STRONG,
        "button_secondary_border_color_hover": ACCENT,
        # Links and accents
        "link_text_color": ACCENT,
        "link_text_color_hover": ACCENT_DARK,
        "link_text_color_active": ACCENT_DARK,
        "link_text_color_visited": ACCENT,
        "color_accent": ACCENT,
        "color_accent_soft": ACCENT_SOFT,
    }

    valid = set(vars(theme))
    settings: dict[str, str] = {}
    for name, value in tokens.items():
        if name in valid:
            settings[name] = value
        dark = f"{name}_dark"
        if dark in valid:
            settings[dark] = value

    # Non-colour tokens (no *_dark twins)
    settings.update(
        block_border_width="1px",
        panel_border_width="1px",
        input_border_width="1px",
        button_border_width="1px",
        block_radius="10px",
        input_radius="8px",
        table_radius="10px",
        button_large_radius="8px",
        button_medium_radius="8px",
        button_small_radius="8px",
        block_label_text_weight="500",
        block_title_text_weight="500",
        button_large_text_weight="500",
        button_medium_text_weight="500",
        button_small_text_weight="500",
        button_transform_active="translateY(1px)",
        button_transition="background 0.15s ease, border-color 0.15s ease",
    )
    settings = {k: v for k, v in settings.items() if k in valid}
    return theme.set(**settings)
