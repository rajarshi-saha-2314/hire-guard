"""Builds the single text field the model sees. Used by BOTH training and prediction.

Sharing one function avoids train/serve skew: if training cleaned text one way and the
API cleaned it another way, the model would quietly see different inputs in production.

Contact details are mapped to shared tokens:
- the Kaggle dataset masks them as `#URL_<hash>#`, `#EMAIL_<hash>#`, `#PHONE_<hash>#`
- our API sees `<EMAIL@domain>` and `<PHONE>` (from guardrails/pii.py) and raw URLs
Both become `urltoken` / `emailtoken` / `phonetoken`, so "has a link / email / phone"
means the same thing at training and prediction time.
"""

import math
import re
from collections.abc import Mapping

import pandas as pd

from app.extraction.fields import EMAIL_RE, PHONE_RE, URL_RE

TEXT_FIELDS = ("title", "company_profile", "description", "requirements", "benefits")

_REPLACEMENTS = (
    (re.compile(r"#URL_[0-9a-f]+#", re.IGNORECASE), " urltoken "),
    (re.compile(r"#EMAIL_[0-9a-f]+#", re.IGNORECASE), " emailtoken "),
    (re.compile(r"#PHONE_[0-9a-f]+#", re.IGNORECASE), " phonetoken "),
    (re.compile(r"<EMAIL@[^>\s]*>"), " emailtoken "),
    (re.compile(re.escape("<PHONE>")), " phonetoken "),
    (EMAIL_RE, " emailtoken "),  # before URL_RE: an email's domain is not a link
    (URL_RE, " urltoken "),
    (PHONE_RE, " phonetoken "),
)
_WHITESPACE_RE = re.compile(r"\s+")


def _as_text(value: object) -> str:
    # pandas uses float NaN for empty cells.
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def normalize_text(text: str) -> str:
    for pattern, token in _REPLACEMENTS:
        text = pattern.sub(token, text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def build_text(record: Mapping[str, object]) -> str:
    """Join the text fields of one posting. A pasted message is just {"description": text}."""
    parts = [_as_text(record.get(name)) for name in TEXT_FIELDS]
    return normalize_text(" ".join(p for p in parts if p))


def build_text_series(df: pd.DataFrame) -> pd.Series:
    return pd.Series([build_text(row) for row in df.to_dict("records")], index=df.index)
