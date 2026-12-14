"""The endpoint override reaches the wire, built the way Marvin builds the provider (only declared credentials pass)."""

import pytest
from fake_server import FakeGeminiServer
from marvin_integration_sdk.ai import AIConfigError, Message, read_credentials

from marvin_ai_google import GoogleProvider


def _host_called(values: dict) -> str:
    server = FakeGeminiServer()
    server.reply_text("ok")
    provider = GoogleProvider.from_credentials(read_credentials(GoogleProvider.credentials, values, require=False))
    provider._http_client = server.client()
    provider.complete([Message("user", "hi")], "gemini-2.5-flash")
    return server.requests[-1].url.host


def test_a_base_url_is_used():
    assert _host_called({"api_key": "k", "base_url": "https://gateway.example.test"}) == "gateway.example.test"


def test_no_base_url_means_the_vendors_own_endpoint(monkeypatch):
    for name in ("ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert _host_called({"api_key": "k", "base_url": None}) == "generativelanguage.googleapis.com"
    assert _host_called({"api_key": "k", "base_url": ""}) == "generativelanguage.googleapis.com"


def test_the_platform_setting_is_named_for_the_vendor():
    assert "GOOGLE_BASE_URL" in [c.env("google") for c in GoogleProvider.credentials]


def test_a_base_url_without_a_key_sends_nothing(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "server-key")
    with pytest.raises(AIConfigError):
        GoogleProvider.from_credentials({"api_key": "", "base_url": "https://gateway.example.test"})._client()
