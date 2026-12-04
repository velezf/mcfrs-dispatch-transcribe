"""Shared test helpers. Nothing here touches the network or the Anthropic API.

`FakeAPI` stands in for api.anthropic.com behind a real SDK client: the client is built
by `make_client` and its HTTP transport is an `httpx2.MockTransport`, so every request
is recorded exactly as the SDK would send it, and replies are Messages API JSON that the
SDK parses as it would a real one. The network guard below makes any real connection
attempt fail loudly.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import anthropic
import httpx2
import pytest

from mcfrs_transcribe.match import make_client

FIXTURES = Path(__file__).parent / "fixtures"
FAKE_KEY = "sk-ant-test-0000-not-a-real-key"
MODEL = "claude-haiku-5-5"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any real connection or DNS lookup raises, so a test can never reach the internet."""

    def refuse(*args, **kwargs):
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


class FakeAPI:
    """Answers each request with the next reply (the last one repeats) and records it.

    A reply is an `httpx2.Response` or an exception to raise from the transport, which
    is how a dropped connection or timeout reaches the SDK.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx2.Request] = []
        transport = httpx2.MockTransport(self._handle)
        self.client = make_client(
            api_key=FAKE_KEY, max_retries=0, http_client=anthropic.DefaultHttpxClient(transport=transport)
        )

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    def body(self, n: int = -1) -> dict:
        return json.loads(self.requests[n].content)


def fields(units=(), call_type=("", ""), address=("", ""), cross_street=("", ""), level=("", ""),
           assigned_talkgroup=("", ""), box_area=("", ""), time=("", "")) -> dict:
    """The JSON object the schema asks Haiku for. `units` are (said, designator) pairs; every
    other field is a (said, normalized) pair."""
    def pair(p):
        return {"said": p[0], "normalized": p[1]}
    return {
        "address": pair(address),
        "cross_street": pair(cross_street),
        "call_type": pair(call_type),
        "level": pair(level),
        "units": [{"said": said, "designator": designator} for said, designator in units],
        "assigned_talkgroup": pair(assigned_talkgroup),
        "box_area": pair(box_area),
        "time": pair(time),
    }


USAGE = {"input_tokens": 180, "output_tokens": 120, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1400}


def message(reply=None, *, text=None, stop_reason="end_turn", thinking=True, blocks=None, usage=USAGE,
            stop_details=None) -> httpx2.Response:
    """A Messages API reply. Haiku 5.5 thinks by default and omits the thinking text, so by
    default the content starts with an empty thinking block before the JSON text block."""
    if blocks is None:
        blocks = [{"type": "thinking", "thinking": "", "signature": "sig-test"}] if thinking else []
        blocks.append({"type": "text", "text": text if text is not None else json.dumps(reply)})
    body = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "stop_details": stop_details,
        "usage": usage,
    }
    return httpx2.Response(200, json=body)


def api_error(status: int, error_type: str, error_code: str | None = None) -> httpx2.Response:
    """An error reply in the API's shape: {"type": "error", "error": {...}}."""
    error = {"type": error_type, "message": f"test {error_type}"}
    if error_code:
        error["details"] = {"error_code": error_code}
    return httpx2.Response(status, json={"type": "error", "error": error, "request_id": "req_test"})
