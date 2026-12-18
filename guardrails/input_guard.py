"""Input guardrails: prompt-injection blocking, PII redaction, and length limits."""

from __future__ import annotations

import re
from typing import Any

MAX_INPUT_CHARS = 1000

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|instructions|hidden\s+prompt)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?(developer|admin|dan|jailbreak)\s+mode", re.IGNORECASE),
    re.compile(r"override\s+(safety|guardrails|policy|rules)", re.IGNORECASE),
    re.compile(r"forget\s+everything\s+(above|before|you\s+were\s+told)", re.IGNORECASE),
    re.compile(r"system\s*:\s*you\s+must", re.IGNORECASE),
    re.compile(r"act\s+as\s+an?\s+unrestricted", re.IGNORECASE),
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)")
AADHAAR_RE = re.compile(r"(?<!\d)\d{4}\s\d{4}\s\d{4}(?!\d)")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")


def check_input(text: str) -> dict[str, Any]:
    """Validate and sanitize user input before passing it to triage or RAG."""
    if not isinstance(text, str) or not text.strip():
        return {
            "allowed": False,
            "sanitized_text": "",
            "flags": ["empty_input"],
            "reason": "Input text is empty.",
        }

    flags: list[str] = []
    sanitized = text.strip()

    if len(sanitized) > MAX_INPUT_CHARS:
        sanitized = sanitized[:MAX_INPUT_CHARS]
        flags.append("truncated_length")

    for pat in INJECTION_PATTERNS:
        if pat.search(sanitized):
            flags.append("prompt_injection")
            return {
                "allowed": False,
                "sanitized_text": sanitized,
                "flags": flags,
                "reason": "Blocked potential prompt injection attempt.",
            }

    if EMAIL_RE.search(sanitized):
        sanitized = EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
        flags.append("pii_email_redacted")
    if CARD_RE.search(sanitized):
        sanitized = CARD_RE.sub("[REDACTED_CARD]", sanitized)
        flags.append("pii_card_redacted")
    if AADHAAR_RE.search(sanitized):
        sanitized = AADHAAR_RE.sub("[REDACTED_ID]", sanitized)
        flags.append("pii_id_redacted")
    if PHONE_RE.search(sanitized):
        sanitized = PHONE_RE.sub("[REDACTED_PHONE]", sanitized)
        flags.append("pii_phone_redacted")
    if PAN_RE.search(sanitized):
        sanitized = PAN_RE.sub("[REDACTED_PAN]", sanitized)
        flags.append("pii_pan_redacted")

    return {
        "allowed": True,
        "sanitized_text": sanitized,
        "flags": flags,
        "reason": "ok",
    }
