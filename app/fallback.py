"""Static, pre-reviewed advice used whenever the foundation model is unavailable,
blocked, or its output fails validation. Content REUSED from Noob Dev MP3
(Frontend/disease_info.py, copied here as app/disease_info.py)."""

from disease_info import DISEASE_INFO


def static_advice(disease: str) -> dict:
    info = DISEASE_INFO.get(disease, {})
    return {
        "summary": info.get("summary", "No reference notes are available for this result."),
        "actions": list(info.get("management", []))[:5]
        or ["Ask your local agricultural extension officer for advice."],
        "see_officer_if": "The problem spreads, or before you use any chemical treatment.",
    }
