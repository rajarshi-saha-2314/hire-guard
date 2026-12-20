"""PII redaction. Runs first in the pipeline, before anything reaches the LLM, DB or LangFuse.

Emails keep their domain (`<EMAIL@gmail.com>`) because "the recruiter uses gmail" is
itself a scam signal; the personal part before the @ is hidden. Phones become `<PHONE>`.
"""

import re

from app.extraction.fields import EMAIL_RE, PHONE_PLACEHOLDER, phone_spans

_ALREADY_REDACTED_USER = "EMAIL"


def _redact_emails(text: str) -> str:
    def replace(match: re.Match) -> str:
        start = match.start()
        is_placeholder = match.group(0).startswith(_ALREADY_REDACTED_USER + "@")
        # Leave our own placeholder alone so redaction is idempotent.
        if is_placeholder and text[start - 1 : start] == "<":
            return match.group(0)
        return f"<EMAIL@{match.group('domain').lower()}>"

    return EMAIL_RE.sub(replace, text)


def _redact_phones(text: str) -> str:
    # Replace from the end so earlier spans keep their positions.
    for start, end in reversed(phone_spans(text)):
        text = text[:start] + PHONE_PLACEHOLDER + text[end:]
    return text


def redact_pii(text: str) -> str:
    # Emails first: in "hr.9876543210@gmail.com" the digits would otherwise be taken as a
    # phone, leaving a broken half-email behind.
    return _redact_phones(_redact_emails(text))
