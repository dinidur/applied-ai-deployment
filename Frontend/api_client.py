"""Thin HTTP client for the Flask inference service.

Kept separate from the UI so the frontend can be pointed at a different
backend (or mocked in a test) without touching any layout code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import requests

import config


class BackendError(RuntimeError):
    """Raised when the inference service cannot return a usable prediction."""


@dataclass(frozen=True)
class Prediction:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]

    @property
    def ranked(self) -> list[tuple[str, float]]:
        """Classes sorted from most to least probable."""
        return sorted(self.probabilities.items(), key=lambda kv: kv[1], reverse=True)


def health() -> tuple[bool, str]:
    """Check whether the backend is reachable.

    Returns (is_up, human_readable_detail).
    """
    try:
        response = requests.get(config.HEALTH_ENDPOINT, timeout=config.HEALTH_TIMEOUT)
    except requests.exceptions.ConnectionError:
        return False, "No response from the inference service"
    except requests.exceptions.Timeout:
        return False, "The inference service timed out"
    except requests.exceptions.RequestException as exc:
        return False, f"{type(exc).__name__}"

    if response.ok:
        return True, "Inference service online"
    return False, f"Service replied with HTTP {response.status_code}"


def predict(image_path: str | Path) -> Prediction:
    """Send one image to POST /predict and parse the response."""
    path = Path(image_path)
    if not path.exists():
        raise BackendError(f"File not found: {path.name}")

    try:
        with path.open("rb") as handle:
            response = requests.post(
                config.PREDICT_ENDPOINT,
                files={"file": (path.name, handle)},
                timeout=config.REQUEST_TIMEOUT,
            )
    except requests.exceptions.ConnectionError as exc:
        raise BackendError(
            f"Cannot reach the inference service at {config.API_URL}. "
            "Start the backend with: python Backend/app.py"
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise BackendError(
            f"The inference service did not respond within "
            f"{config.REQUEST_TIMEOUT:.0f}s."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise BackendError(f"Request failed: {exc}") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise BackendError(
            f"The service returned a non-JSON response (HTTP {response.status_code})."
        ) from exc

    if not response.ok or "error" in payload:
        raise BackendError(
            payload.get("error", f"The service returned HTTP {response.status_code}.")
        )

    try:
        return Prediction(
            predicted_class=str(payload["predicted_class"]),
            confidence=float(payload["confidence"]),
            probabilities={str(k): float(v) for k, v in payload["probabilities"].items()},
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise BackendError("The service response was missing expected fields.") from exc
