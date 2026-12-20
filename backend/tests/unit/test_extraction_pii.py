import pytest

from app.extraction.fields import extract_fields
from app.guardrails.pii import redact_pii

# --- extraction -------------------------------------------------------------------------


def test_extracts_emails_and_lowercased_domains():
    f = extract_fields("Mail HR.Team@Gmail.com or jobs@infosys.com")
    assert f.emails == ["HR.Team@Gmail.com", "jobs@infosys.com"]
    assert f.email_domains == ["gmail.com", "infosys.com"]


@pytest.mark.parametrize(
    "phone",
    [
        "9876543210",
        "+91 9876543210",
        "+91-98765-43210",
        "98765 43210",
        "09876543210",
        "987 654 3210",
    ],
)
def test_extracts_indian_phone_formats(phone):
    assert extract_fields(f"Call {phone} now").phones == [phone]


@pytest.mark.parametrize(
    "text",
    [
        "Order id 1234567890",  # starts with 1, not a mobile number
        "Ref 98765432101234",  # too long
        "Salary Rs 60000-70000 per month",  # money range, not a phone
    ],
)
def test_ignores_non_phone_numbers(text):
    assert extract_fields(text).phones == []


def test_extracts_urls_and_short_urls():
    f = extract_fields("Apply at https://careers.tcs.com/jobs. Or bit.ly/abc123, www.x.in/form!")
    assert "https://careers.tcs.com/jobs" in f.urls  # trailing "." stripped
    assert "bit.ly/abc123" in f.urls
    assert "www.x.in/form" in f.urls
    assert f.short_urls == ["bit.ly/abc123"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Pay ₹1,999 now", "₹1,999"),
        ("Fee Rs. 500 only", "Rs. 500"),
        ("INR 2000 deposit", "INR 2000"),
        ("just 750 rupees", "750 rupees"),
        ("amount 1999/- today", "1999/-"),
    ],
)
def test_extracts_money(text, expected):
    assert expected in extract_fields(text).money


def test_extracts_from_redacted_placeholders():
    f = extract_fields("Contact <EMAIL@gmail.com> or <PHONE> / <PHONE>")
    assert f.email_domains == ["gmail.com"]
    assert f.phones == ["<PHONE>", "<PHONE>"]


# --- PII redaction ----------------------------------------------------------------------


def test_redacts_email_keeping_domain():
    assert redact_pii("Write to priya.sharma@Gmail.com") == "Write to <EMAIL@gmail.com>"


def test_redacts_phones():
    out = redact_pii("Call +91 98765 43210 or 9123456789.")
    assert out == "Call <PHONE> or <PHONE>."


def test_email_with_digits_is_not_split_into_phone():
    assert redact_pii("hr.9876543210@gmail.com") == "<EMAIL@gmail.com>"


def test_redaction_is_idempotent():
    once = redact_pii("Mail a@b.com, call 9876543210")
    assert redact_pii(once) == once


def test_redaction_keeps_money_and_urls():
    text = "Pay Rs 60000-70000 at bit.ly/x"
    assert redact_pii(text) == text


def test_no_raw_pii_left():
    raw = "Contact rahul.k@yahoo.co.in / 8888899999 for the offer"
    out = redact_pii(raw)
    assert "rahul.k" not in out and "8888899999" not in out
