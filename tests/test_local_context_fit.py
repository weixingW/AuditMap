"""When vLLM refuses a request because prompt plus max_tokens exceeds max_model_len, the upstream client halves
max_tokens (down to 1024) for a model in SVH_LOCAL_MODELS; any other error is returned unchanged."""
import asyncio
import json

import httpx

from svh.gateway.upstream import UpstreamClient

CTX = ("This model's maximum context length is 131072 tokens. However, you requested {n} output tokens and your "
       "prompt contains at least {p} input tokens, for a total of at least 131073 tokens.")


def _client(monkeypatch, fits_below):
    monkeypatch.setenv("SVH_LOCAL_OPENAI_BASE", "http://127.0.0.1:9")
    monkeypatch.setenv("SVH_LOCAL_MODELS", "qwen3-vl-8b-thinking")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        n = json.loads(request.content)["max_tokens"]
        seen.append(n)
        if n >= fits_below:
            return httpx.Response(400, json={"type": "error", "error": {
                "type": "BadRequestError", "message": CTX.format(n=n, p=131073 - n)}})
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"})

    c = UpstreamClient()
    c._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return c, seen


def test_a_context_overflow_is_retried_with_a_smaller_output_budget(monkeypatch):
    c, seen = _client(monkeypatch, fits_below=5000)
    status, body = asyncio.run(c.messages({"model": "qwen3-vl-8b-thinking", "max_tokens": 128000, "messages": []}))
    assert status == 200 and seen == [16384, 8192, 4096]


def test_a_prompt_that_fills_the_context_still_reports_the_refusal(monkeypatch):
    c, seen = _client(monkeypatch, fits_below=0)
    status, body = asyncio.run(c.messages({"model": "qwen3-vl-8b-thinking", "max_tokens": 128000, "messages": []}))
    assert status == 400 and seen == [16384, 8192, 4096, 2048, 1024]


def test_other_errors_and_other_models_are_not_retried(monkeypatch):
    c, seen = _client(monkeypatch, fits_below=0)
    status, _ = asyncio.run(c.messages({"model": "not-listed", "max_tokens": 128000, "messages": []}))
    assert status == 400 and seen == [128000]                 # no clamp and no halving outside SVH_LOCAL_MODELS


def test_requests_go_to_the_configured_base_with_an_optional_bearer_token(monkeypatch):
    monkeypatch.setenv("SVH_LOCAL_OPENAI_BASE", "http://127.0.0.1:9/")
    monkeypatch.setenv("SVH_UPSTREAM_API_KEY", "sk-test")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(200, json={"choices": []})

    c = UpstreamClient()
    c._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(c.post_path("/v1/chat/completions", {"model": "m"}))[0] == 200
    assert seen == [("http://127.0.0.1:9/v1/chat/completions", "Bearer sk-test")]
    monkeypatch.delenv("SVH_UPSTREAM_API_KEY")
    c = UpstreamClient()
    c._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(c.post_path("/v1/chat/completions", {"model": "m"}))
    assert seen[-1][1] is None


def test_an_unconfigured_upstream_is_a_clear_502(monkeypatch):
    monkeypatch.delenv("SVH_LOCAL_OPENAI_BASE", raising=False)
    status, body = asyncio.run(UpstreamClient().messages({"model": "m", "max_tokens": 10, "messages": []}))
    assert status == 502 and "SVH_LOCAL_OPENAI_BASE" in body["error"]["message"]
