"""Deterministic field extraction with regex (no LLM).

The graph runs this on *redacted* text, so it also understands the placeholders that
guardrails/pii.py leaves behind: `<EMAIL@gmail.com>` still yields the domain, and
`<PHONE>` still counts as a phone number.
"""

import re

from pydantic import BaseModel, Field

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@(?P<domain>[A-Za-z0-9.-]+\.[A-Za-z]{2,})")

# Indian mobile numbers: optional +91 / 91 / 0 prefix, then 10 digits starting with 6-9.
# Only common groupings are accepted (10 together, 5+5, 3+3+4) so random digit runs don't match.
PHONE_RE = re.compile(
    r"(?<![\d+])"
    r"(?:\+91[\s-]?|91[\s-]|0)?"
    r"(?:[6-9]\d{9}|[6-9]\d{4}[\s-]\d{5}|[6-9]\d{2}[\s-]\d{3}[\s-]\d{4})"
    r"(?!\d)"
)
PHONE_PLACEHOLDER = "<PHONE>"

# Link shorteners hide the real destination, which scammers like.
SHORTENER_DOMAINS = (
    "bit.ly",
    "tinyurl.com",
    "goo.gl",
    "t.co",
    "cutt.ly",
    "rb.gy",
    "is.gd",
    "ow.ly",
    "shorturl.at",
    "tiny.cc",
    "rebrand.ly",
    "t.ly",
    "s.id",
    "bitly.com",
)
_SHORTENER_ALT = "|".join(re.escape(d) for d in SHORTENER_DOMAINS)
URL_RE = re.compile(
    rf"(?:https?://|www\.)[^\s<>\"']+|(?<![\w.@])(?:{_SHORTENER_ALT})/[^\s<>\"']+",
    re.IGNORECASE,
)
SHORT_URL_RE = re.compile(rf"^(?:https?://)?(?:www\.)?(?:{_SHORTENER_ALT})/", re.IGNORECASE)

# Money: "₹1,999", "Rs. 500", "INR 2000", "5000 rupees", "1999/-".
_AMOUNT = r"\d[\d,]*(?:\.\d+)?"
MONEY_RE = re.compile(
    rf"(?:₹|\brs\.?|\binr)\s?{_AMOUNT}(?:\s?(?:k|lakhs?|lacs?|crores?)\b)?"
    rf"|{_AMOUNT}\s?(?:rupees\b|/-)",
    re.IGNORECASE,
)

_TRAILING_PUNCT = ".,;:!?)]}"


class ExtractedFields(BaseModel):
    emails: list[str] = Field(default_factory=list)
    email_domains: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)
    short_urls: list[str] = Field(default_factory=list)
    money: list[str] = Field(default_factory=list)


def _unique(items: list[str]) -> list[str]:
    # dict keeps insertion order, so the first occurrence wins.
    return list(dict.fromkeys(items))


def money_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in MONEY_RE.finditer(text)]


def phone_spans(text: str) -> list[tuple[int, int]]:
    """Phone matches that are not part of a money amount (e.g. "Rs 60000-70000")."""
    money = money_spans(text)

    def inside_money(start: int, end: int) -> bool:
        return any(start < m_end and end > m_start for m_start, m_end in money)

    return [m.span() for m in PHONE_RE.finditer(text) if not inside_money(*m.span())]


def extract_fields(text: str) -> ExtractedFields:
    emails = [m.group(0) for m in EMAIL_RE.finditer(text)]
    domains = [m.group("domain").lower() for m in EMAIL_RE.finditer(text)]

    phones = [text[s:e] for s, e in phone_spans(text)]
    phones += [PHONE_PLACEHOLDER] * text.count(PHONE_PLACEHOLDER)

    urls = [m.group(0).rstrip(_TRAILING_PUNCT) for m in URL_RE.finditer(text)]
    short_urls = [u for u in urls if SHORT_URL_RE.match(u)]

    money = [m.group(0).strip() for m in MONEY_RE.finditer(text)]

    return ExtractedFields(
        emails=_unique(emails),
        email_domains=_unique(domains),
        phones=phones,  # duplicates kept: the count of placeholders is meaningful
        urls=_unique(urls),
        short_urls=_unique(short_urls),
        money=_unique(money),
    )
