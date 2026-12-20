"""client_ip(): which address the rate limit counts against."""

import pytest
from starlette.requests import Request

from app.cache.rate_limit import client_ip


def make_request(headers: dict[str, str], peer: str = "10.0.0.1") -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/analyze",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": (peer, 12345),
    }
    return Request(scope)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("203.0.113.7", "203.0.113.7"),
        ("203.0.113.7, 10.0.0.1, 10.0.0.2", "203.0.113.7"),  # first entry = original client
        ("  198.51.100.23 ,10.0.0.1", "198.51.100.23"),
        ("2001:db8::1, 10.0.0.1", "2001:db8::1"),
    ],
)
def test_first_forwarded_entry_is_the_client(header, expected):
    assert client_ip(make_request({"X-Forwarded-For": header})) == expected


@pytest.mark.parametrize(
    "forged",
    ["", "   ", "not-an-ip", "evil\r\nkey", "x" * 500 + ", 203.0.113.7", "unknown"],
)
def test_malformed_header_falls_back_to_peer_address(forged):
    # A forged, non-IP header can't become a Redis key or impersonate another client.
    assert client_ip(make_request({"X-Forwarded-For": forged})) == "10.0.0.1"


def test_no_header_uses_peer_address():
    assert client_ip(make_request({})) == "10.0.0.1"
