"""PII protection BEFORE anything reaches the foundation model.

Layer 1 (always): regex for Sri Lankan identifiers - NIC (old and new), mobile and
                  landline numbers, e-mail addresses.
Layer 2 (default on): Amazon Comprehend DetectPiiEntities for names and addresses,
                  which regex cannot find reliably.
Layer 3 (in Bedrock): the guardrail's sensitive-information filter (infra/create_guardrail.py).

Fail-closed: if layer 2 is enabled and Comprehend fails, PIIProtectionError is raised and
the caller must NOT send the text to the model.
"""

import re

PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("NIC", re.compile(r"\b(?:19|20)\d{10}\b")),                 # new 12-digit NIC
    ("NIC", re.compile(r"\b\d{9}[VvXx]\b")),                     # old 9 digits + V/X
    # mobile or landline: +94 / 0094 / 0, then 9 digits with optional spaces or hyphens
    ("PHONE", re.compile(r"(?:\+94|0094|\b0)(?:[\s-]?\d){9}\b")),
]

COMPREHEND_TYPES = {"NAME", "ADDRESS", "EMAIL", "PHONE", "BANK_ACCOUNT_NUMBER",
                    "CREDIT_DEBIT_NUMBER", "PASSPORT_NUMBER", "DRIVER_ID"}


class PIIProtectionError(Exception):
    """PII screening could not be completed - do not send the text onward."""


def redact_regex(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pattern in PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        found += [label] * n
    return text, found


def redact_comprehend(text: str, client) -> tuple[str, list[str]]:
    try:
        entities = client.detect_pii_entities(Text=text, LanguageCode="en")["Entities"]
    except Exception as exc:  # network, throttling, permissions ...
        raise PIIProtectionError(f"Comprehend unavailable: {type(exc).__name__}") from exc
    found = []
    # Replace from the end so earlier offsets stay valid.
    for ent in sorted(entities, key=lambda e: e["BeginOffset"], reverse=True):
        if ent["Type"] in COMPREHEND_TYPES and ent.get("Score", 0) >= 0.5:
            text = text[:ent["BeginOffset"]] + f"[{ent['Type']}]" + text[ent["EndOffset"]:]
            found.append(ent["Type"])
    return text, found


def redact(text: str, comprehend_client=None, use_comprehend: bool = True) -> tuple[str, list[str]]:
    """Return (safe_text, list_of_redacted_types). Never returns the original values."""
    if not text:
        return "", []
    text, found = redact_regex(text)
    if use_comprehend:
        if comprehend_client is None:
            raise PIIProtectionError("Comprehend client not configured")
        text, more = redact_comprehend(text, comprehend_client)
        found += more
    return text, sorted(found)


def contains_pii(text: str) -> bool:
    """Used on model OUTPUT: a leak check, regex only."""
    return any(p.search(text) for _, p in PATTERNS)
