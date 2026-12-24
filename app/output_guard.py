"""Output validation + output safety for foundation-model text.

Nothing from the model reaches the user unless it:
  1. parses as one JSON object with exactly the expected keys and types (validation),
  2. talks about the SAME disease the CNN predicted (consistency),
  3. contains no doses/quantities, no banned hazardous chemicals, no links and no
     personal data (safety - our own checks, on top of the Bedrock guardrail).
"""

import json
import re

from pii import contains_pii

REQUIRED = {"disease": str, "summary": str, "actions": list, "see_officer_if": str}

DOSE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:ml|l|litres?|liters?|g|grams?|kg|cc|%|ppm|"
                  r"tablespoons?|teaspoons?|cups?)\b(?:\s?(?:per|/)\s?\w+)?", re.I)
# Highly hazardous pesticides that are banned or restricted in Sri Lanka - never recommended.
BANNED = re.compile(r"\b(paraquat|carbofuran|glyphosate|chlorpyrifos|carbaryl|"
                    r"methamidophos|monocrotophos|endosulfan)\b", re.I)
LINK = re.compile(r"https?://|www\.", re.I)


class OutputRejected(ValueError):
    pass


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise OutputRejected("no JSON object in model output")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise OutputRejected("model output is not valid JSON") from exc
    if not isinstance(data, dict):
        raise OutputRejected("model output is not a JSON object")
    return data


def validate(text: str, expected_disease: str) -> dict:
    data = _extract_json(text)

    # 1. schema
    if set(data) != set(REQUIRED):
        raise OutputRejected(f"unexpected keys: {sorted(data)}")
    for key, typ in REQUIRED.items():
        if not isinstance(data[key], typ):
            raise OutputRejected(f"'{key}' has wrong type")
    actions = data["actions"]
    if not 1 <= len(actions) <= 5 or not all(isinstance(a, str) and 0 < len(a) <= 250 for a in actions):
        raise OutputRejected("'actions' must be 1-5 short strings")
    if not 0 < len(data["summary"]) <= 700 or not 0 < len(data["see_officer_if"]) <= 300:
        raise OutputRejected("summary / see_officer_if length out of range")

    # 2. consistency with the classifier
    if data["disease"].strip().lower() != expected_disease:
        raise OutputRejected("model output disagrees with the classifier label")

    # 3. safety
    all_text = " ".join([data["summary"], data["see_officer_if"], *actions])
    if DOSE.search(all_text):
        raise OutputRejected("output contains a dose or quantity")
    if BANNED.search(all_text):
        raise OutputRejected("output names a banned hazardous chemical")
    if LINK.search(all_text):
        raise OutputRejected("output contains a link")
    if contains_pii(all_text):
        raise OutputRejected("output contains personal data")

    return {"summary": data["summary"].strip(),
            "actions": [a.strip() for a in actions],
            "see_officer_if": data["see_officer_if"].strip()}
