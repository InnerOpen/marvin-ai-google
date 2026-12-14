"""A configured base URL's server can't send the request somewhere else, and the SDK's other client defaults stay."""

from contextlib import suppress

import pytest
from google import genai
from google.genai import errors, types
from loopback import clear_proxies, serve
from marvin_integration_sdk.ai import Message, ToolDefinition

from marvin_ai_google import GoogleProvider

HI = [Message("user", "hi")]
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}
TOOLS = [ToolDefinition(name="look", description="Look", input_schema=SCHEMA)]

CALLS = {
    "complete": lambda p: p.complete(HI, "m"),
    "tools": lambda p: p.complete_with_tools(HI, "m", TOOLS),
    "structured": lambda p: p.execute_operation(HI, "m", SCHEMA),
    "embed": lambda p: p.embed(["hi"], "m"),
    "list_models": lambda p: p.list_models(),
    "test_connection": lambda p: p.test_connection(),
}


@pytest.fixture(autouse=True)
def no_proxies(monkeypatch):
    clear_proxies(monkeypatch)
    for name in ("GOOGLE_GEMINI_BASE_URL", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("call", CALLS)
def test_a_redirect_from_a_base_url_is_not_followed(call):
    with (
        serve() as (elsewhere, reached),
        serve(307, headers={"location": f"{elsewhere}/landed"}) as (url, requests),
        suppress(Exception),  # what the call makes of the answer doesn't matter here
    ):
        CALLS[call](GoogleProvider("k", base_url=url))
    assert requests, "the configured server was never called"
    assert reached == []


def test_a_redirect_is_reported_as_the_answer_it_is():
    with serve(307, headers={"location": "/landed"}) as (url, requests), pytest.raises(errors.APIError) as raised:
        GoogleProvider("k", base_url=url).complete(HI, "m")
    assert raised.value.code == 307
    assert len(requests) == 1  # not followed, and not retried


def _http(client) -> object:
    return client._api_client._httpx_client


def _settings(client) -> dict:
    """What the SDK configured on its httpx client (proxy mounts from the environment included)."""
    http = _http(client)

    def transport(t) -> tuple:
        if t is None:
            return ()
        pool = t._pool
        context = pool._ssl_context
        return (
            type(pool).__name__,
            str(getattr(pool, "_proxy_url", None)),
            pool._max_connections,
            pool._max_keepalive_connections,
            context.verify_mode,
            len(context.get_ca_certs()),
        )

    return {
        "type": type(http).__name__,
        "timeout": http.timeout,
        "trust_env": http.trust_env,
        "retry_options": client._api_client._http_options.retry_options,
        "transport": transport(http._transport),
        "mounts": {pattern.pattern: transport(t) for pattern, t in http._mounts.items()},
    }


def test_only_redirect_following_differs_from_the_sdks_own_client(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.test:3128")
    ours = GoogleProvider("k", base_url="https://gateway.example.test")._client()
    theirs = genai.Client(api_key="k", http_options=types.HttpOptions(base_url="https://gateway.example.test"))
    assert _settings(ours) == _settings(theirs)
    assert "proxy.example.test" in str(_settings(ours)["mounts"])
    assert (_http(ours).follow_redirects, _http(theirs).follow_redirects) == (False, True)


def test_callers_client_args_are_kept():
    options = types.HttpOptions(client_args={"trust_env": False})
    http = _http(GoogleProvider("k", base_url="https://gateway.example.test", http_options=options)._client())
    assert (http.trust_env, http.follow_redirects) == (False, False)
    assert options.client_args == {"trust_env": False}


def test_the_vendors_own_endpoint_keeps_the_sdks_client():
    assert _http(GoogleProvider("k")._client()).follow_redirects is True


def test_a_proxy_from_the_environment_carries_the_request(monkeypatch):
    answer = {"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
    with serve(body=answer) as (proxy, requests):
        monkeypatch.setenv("HTTP_PROXY", proxy)
        assert GoogleProvider("k", base_url="http://gateway.example.test").complete(HI, "m").content == "ok"
    assert requests == ["POST http://gateway.example.test/v1beta/models/m:generateContent"]
