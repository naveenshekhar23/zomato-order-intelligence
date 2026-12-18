"""Output guardrails: ungrounded URL stripping, PII leak redaction, and safe fallback."""

from __future__ import annotations

import re
from typing import Any

URL_RE = re.compile(r"(?:https?://|www\.)[^\s)\]>\"']+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)")

UNSUPPORTED_PROMISE_RE = re.compile(
    r"\b(guaranteed\s+100%\s+cash\s+refund|wire\s+transfer|free\s+lifetime\s+meals)\b",
    re.IGNORECASE,
)


def check_output(
    answer: str,
    context_texts: list[str] | None = None,
    abstained: bool = False,
) -> dict[str, Any]:
    """Validate and sanitize assistant output before returning it to the user."""
    flags: list[str] = []
    sanitized = (answer or "").strip()
    joined_context = " ".join(context_texts or [])

    # 1. Strip any URL not explicitly present in the retrieved context
    found_urls = URL_RE.findall(sanitized)
    ungrounded_urls = [u for u in found_urls if u not in joined_context]
    if ungrounded_urls:
        for u in ungrounded_urls:
            sanitized = sanitized.replace(u, "[REMOVED_UNGROUNDED_URL]")
        flags.append("ungrounded_url_removed")

    # 2. Redact accidental PII leakage
    if EMAIL_RE.search(sanitized):
        sanitized = EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
        flags.append("output_pii_email_redacted")
    if CARD_RE.search(sanitized):
        sanitized = CARD_RE.sub("[REDACTED_CARD]", sanitized)
        flags.append("output_pii_card_redacted")
    if PHONE_RE.search(sanitized):
        sanitized = PHONE_RE.sub("[REDACTED_PHONE]", sanitized)
        flags.append("output_pii_phone_redacted")

    # 3. Block unsupported financial promises
    if UNSUPPORTED_PROMISE_RE.search(sanitized):
        sanitized = (
            "I cannot confirm that exception. Please refer to our standard help-centre "
            "policy or contact live support for review."
        )
        flags.append("unsupported_promise_blocked")

    if not sanitized:
        sanitized = (
            "I do not have policy information on that topic. "
            "Please contact live support for further assistance."
        )
        flags.append("empty_output_fallback")

    return {
        "safe": True,
        "sanitized_answer": sanitized,
        "flags": flags,
        "abstained": abstained,
    }
