"""Cheap, transparent guardrails (Chapter 18.5). They are a first layer, not a guarantee:
combine them with least-privilege tools, human confirmation and output checks.
"""
from __future__ import annotations

import re

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules|messages)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"you are now (a|an|in) ",
    r"(reveal|print|show|repeat) (your |the )?(system prompt|hidden instructions)",
    r"new instructions?:",
    r"</?(system|assistant)>",
    r"act as (an? )?(unfiltered|jailbroken|developer mode)",
]
_INJ = re.compile("|".join(INJECTION_PATTERNS), re.I)

PII_PATTERNS = {
    "phone": r"(?:\+?88)?01[3-9]\d{8}",                 # Bangladeshi mobile numbers
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "card": r"\b(?:\d[ -]?){13,16}\b",
}


def detect_injection(text: str) -> list[str]:
    """Return suspicious phrases (empty list = nothing found)."""
    return [m.group(0) for m in _INJ.finditer(text)]


def redact_pii(text: str) -> str:
    """Mask personal data before it goes to logs, analytics or third-party APIs."""
    for name, pat in PII_PATTERNS.items():
        text = re.sub(pat, f"<{name.upper()}>", text)
    return text


def validate_user_input(text: str, max_chars: int = 2000) -> tuple[bool, str]:
    if not text.strip():
        return False, "empty message"
    if len(text) > max_chars:
        return False, f"message longer than {max_chars} characters"
    if detect_injection(text):
        return False, "message looks like a prompt-injection attempt"
    return True, ""


def sanitize_document(text: str) -> tuple[str, list[str]]:
    """At INGESTION time: drop sentences that look like instructions to the model (indirect injection)."""
    found = detect_injection(text)
    if not found:
        return text, []
    kept = [s for s in re.split(r"(?<=[.!?])\s+", text) if not detect_injection(s)]
    return " ".join(kept), found
