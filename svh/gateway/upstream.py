"""Client for the OpenAI-compatible model server (e.g. vLLM) behind the gateway.

Paths: /v1/messages (Responses->Messages shim, for models in SVH_LOCAL_MODELS), /v1/chat/completions and
/v1/responses (passed through). Environment: SVH_LOCAL_OPENAI_BASE (base URL without /v1), SVH_LOCAL_MODELS
(comma-separated served model ids), SVH_LOCAL_MAX_TOKENS (output cap, default 16384), SVH_UPSTREAM_API_KEY (optional).
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any, AsyncIterator

import httpx

MESSAGES_PATH = "/v1/messages"
OPENAI_RESPONSES_PATH = "/v1/responses"
OPENAI_CHAT_PATH = "/v1/chat/completions"

ENV_BASE = "SVH_LOCAL_OPENAI_BASE"
ENV_MODELS = "SVH_LOCAL_MODELS"
ENV_MAX_TOKENS = "SVH_LOCAL_MAX_TOKENS"
ENV_API_KEY = "SVH_UPSTREAM_API_KEY"


def local_models_from_env() -> set[str]:
    return {m.strip() for m in (os.environ.get(ENV_MODELS) or "").split(",") if m.strip()}


class UpstreamClient:
    """Async HTTP client for the upstream server."""

    _RETRY_STATUS = {429, 500, 502, 503, 504}

    # Status reported for transport failures, which have none of their own (0 would read as success).
    _TRANSPORT_FAILURE = 502

    def __init__(self, timeout: float = 900.0) -> None:
        self.base_url = (os.environ.get(ENV_BASE) or "").rstrip("/")
        self.local_models = local_models_from_env()
        # Clamp the config's max_tokens, which a server with a shorter max_model_len would refuse.
        self.local_max_tokens = int(os.environ.get(ENV_MAX_TOKENS) or 16384)
        self.api_key = (os.environ.get(ENV_API_KEY) or "").strip()
        self._client = httpx.AsyncClient(timeout=timeout)

    def _url(self, path: str) -> str:
        return self.base_url + path

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _not_configured(self) -> tuple[int, dict[str, Any]]:
        return self._TRANSPORT_FAILURE, {"error": {"type": "upstream_not_configured",
                                                   "message": f"{ENV_BASE} is not set; point it at the model "
                                                              f"server (e.g. http://127.0.0.1:8000)"}}

    def _clamp_local(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Cap max_tokens for a model in SVH_LOCAL_MODELS."""
        if str((payload or {}).get("model") or "") not in self.local_models:
            return payload
        want = payload.get("max_tokens")
        if isinstance(want, int) and want > self.local_max_tokens:
            payload = dict(payload)
            payload["max_tokens"] = self.local_max_tokens
        return payload

    async def messages(self, payload: dict[str, Any], max_attempts: int = 5
                       ) -> tuple[int, dict[str, Any]]:
        """Non-streaming Messages call. On vLLM's context-length refusal, halve max_tokens (down to 1024) and retry."""
        payload = self._clamp_local(payload)
        status, parsed = await self._messages_once(payload, max_attempts)
        while (status == 400 and str(payload.get("model") or "") in self.local_models
               and "maximum context length" in json.dumps(parsed)
               and isinstance(payload.get("max_tokens"), int) and payload["max_tokens"] // 2 >= 1024):
            payload = {**payload, "max_tokens": payload["max_tokens"] // 2}
            status, parsed = await self._messages_once(payload, max_attempts)
        return status, parsed

    async def _messages_once(self, payload: dict[str, Any], max_attempts: int
                             ) -> tuple[int, dict[str, Any]]:
        return await self.post_path(MESSAGES_PATH, payload, max_attempts=max_attempts)

    async def post_path(self, path: str, payload: dict[str, Any],
                        max_attempts: int = 5) -> tuple[int, dict[str, Any]]:
        """POST with retries on throttling/5xx. Returns (status, parsed JSON body)."""
        if not self.base_url:
            return self._not_configured()
        url = self._url(path)
        body = json.dumps(payload).encode()
        last: tuple[int, dict[str, Any]] = (self._TRANSPORT_FAILURE, {})
        for attempt in range(max_attempts):
            try:
                r = await self._client.post(url, content=body, headers=self._headers())
            except Exception as e:                                     # noqa: BLE001
                last = (self._TRANSPORT_FAILURE,
                        {"error": {"type": type(e).__name__,
                                   "message": str(e)[:500]}})
                await asyncio.sleep(min(2 ** attempt, 30))
                continue
            try:
                parsed = r.json()
            except Exception:
                parsed = {"error": {"type": "non_json_response",
                                    "message": r.text[:2000]}}
            if r.status_code in self._RETRY_STATUS and attempt < max_attempts - 1:
                # Retry-After if given, else exponential backoff with deterministic jitter.
                ra = r.headers.get("retry-after")
                delay = float(ra) if (ra or "").replace(".", "", 1).isdigit() \
                    else min(2 ** attempt, 30) + (attempt * 0.37)
                await asyncio.sleep(delay)
                last = (r.status_code, parsed)
                continue
            return r.status_code, parsed
        return last

    async def stream_path(self, path: str, payload: dict[str, Any]
                          ) -> AsyncIterator[tuple[str, bytes]]:
        """Streaming POST. Yields ("raw", bytes) to forward verbatim, or one ("error", body) and stops."""
        if not self.base_url:
            yield "error", json.dumps(self._not_configured()[1]).encode()
            return
        url = self._url(path)
        body = json.dumps(payload).encode()
        async with self._client.stream("POST", url, content=body,
                                       headers=self._headers()) as resp:
            if resp.status_code >= 400:
                detail = await resp.aread()
                yield "error", detail
                return
            async for chunk in resp.aiter_raw():
                if chunk:
                    yield "raw", chunk

    async def aclose(self) -> None:
        await self._client.aclose()


# --- usage extraction -------------------------------------------------------------
# Thinking/reasoning and cached-token counts are subsets of the totals they belong to; never add them twice.

def usage_from_response(body: dict[str, Any]) -> dict[str, int]:
    """Token buckets of a non-streaming Messages response."""
    u = body.get("usage") or {}
    details = u.get("output_tokens_details") or {}
    return {
        "input_tokens": int(u.get("input_tokens") or 0),
        "output_tokens": int(u.get("output_tokens") or 0),
        "cache_read_tokens": int(u.get("cache_read_input_tokens") or 0),
        "cache_write_tokens": int(u.get("cache_creation_input_tokens") or 0),
        "thinking_tokens": int(details.get("thinking_tokens") or 0),
    }


def count_tool_uses(body: dict[str, Any]) -> int:
    """Number of tool_use blocks in a non-streaming Messages response."""
    return sum(1 for b in (body.get("content") or [])
               if isinstance(b, dict) and b.get("type") == "tool_use")


# --- OpenAI-surface usage extraction ----------------------------------------------

def usage_from_openai_chat(body: dict[str, Any]) -> dict[str, int]:
    u = body.get("usage") or {}
    det = u.get("prompt_tokens_details") or {}
    cached = int(det.get("cached_tokens") or 0)
    prompt = int(u.get("prompt_tokens") or 0)
    cdet = u.get("completion_tokens_details") or {}
    return {
        "input_tokens": max(0, prompt - cached),
        "output_tokens": int(u.get("completion_tokens") or 0),
        "cache_read_tokens": cached,
        "cache_write_tokens": 0,
        "thinking_tokens": int(cdet.get("reasoning_tokens") or 0),
    }


def usage_from_openai_responses(body: dict[str, Any]) -> dict[str, int]:
    u = body.get("usage") or {}
    det = u.get("input_tokens_details") or {}
    cached = int(det.get("cached_tokens") or 0)
    written = int(det.get("cache_write_tokens") or 0)
    total_in = int(u.get("input_tokens") or 0)
    odet = u.get("output_tokens_details") or {}
    return {
        "input_tokens": max(0, total_in - cached),
        "output_tokens": int(u.get("output_tokens") or 0),
        "cache_read_tokens": cached,
        "cache_write_tokens": written,
        "thinking_tokens": int(odet.get("reasoning_tokens") or 0),
    }


def count_openai_chat_tool_calls(body: dict[str, Any]) -> int:
    n = 0
    for ch in body.get("choices") or []:
        msg = (ch or {}).get("message") or {}
        n += len(msg.get("tool_calls") or [])
    return n


def count_openai_responses_tool_calls(body: dict[str, Any]) -> int:
    return sum(1 for it in (body.get("output") or [])
               if isinstance(it, dict)
               and it.get("type") in ("function_call", "custom_tool_call"))


class OpenAIStreamUsage:
    """Accumulate usage, tool calls (deduplicated by id) and reasoning from an OpenAI-shaped SSE stream."""

    def __init__(self, usage_fn) -> None:
        self._usage_fn = usage_fn
        self.buffer = b""
        self.usage = {"input_tokens": 0, "output_tokens": 0,
                      "cache_read_tokens": 0, "cache_write_tokens": 0,
                      "thinking_tokens": 0}
        self._call_ids: set[str] = set()
        # Codex drops reasoning items from its transcript, so this is the only copy (see SVH_REASONING_DIR).
        self.reasoning_parts: list[str] = []
        self._reasoning_deltas: list[str] = []
        self.output_text: list[str] = []
        self.calls: list[dict[str, str]] = []

    @property
    def tool_calls(self) -> int:
        return len(self._call_ids)

    @property
    def reasoning(self) -> str:
        """The turn's chain-of-thought, preferring the terminal item over streamed deltas."""
        if self.reasoning_parts:
            return "\n".join(p for p in self.reasoning_parts if p.strip()).strip()
        return "".join(self._reasoning_deltas).strip()

    def feed(self, chunk: bytes) -> None:
        self.buffer += chunk
        while b"\n\n" in self.buffer:
            frame, self.buffer = self.buffer.split(b"\n\n", 1)
            for line in frame.split(b"\n"):
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == b"[DONE]":
                    continue
                try:
                    evt = json.loads(raw)
                except Exception:
                    continue
                self._on_event(evt)

    def _on_event(self, evt: dict[str, Any]) -> None:
        # /responses: usage rides on the completed response object.
        resp = evt.get("response")
        if isinstance(resp, dict) and resp.get("usage"):
            u = self._usage_fn(resp)
            if any(u.values()):
                self.usage = u
            for item in resp.get("output") or []:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype in ("function_call", "custom_tool_call", "mcp_call"):
                    self._call_ids.add(str(item.get("id") or item.get("call_id")
                                           or len(self._call_ids)))
                    self.calls.append({"name": str(item.get("name") or ""),
                                       "arguments": str(item.get("arguments") or "")})
                elif itype == "reasoning":
                    for part in item.get("content") or []:
                        if isinstance(part, dict) and part.get("text"):
                            self.reasoning_parts.append(str(part["text"]))
                elif itype == "message":
                    for part in item.get("content") or []:
                        if isinstance(part, dict) and part.get("text"):
                            self.output_text.append(str(part["text"]))
        # /chat/completions: usage on a terminal chunk.
        elif evt.get("usage"):
            u = self._usage_fn(evt)
            if any(u.values()):
                self.usage = u

        # Deltas are a fallback for servers that omit reasoning content from response.completed.
        etype = evt.get("type") or ""
        if etype == "response.reasoning_text.done" and evt.get("text"):
            self.reasoning_parts.append(str(evt["text"]))
        elif etype == "response.reasoning_text.delta" and evt.get("delta"):
            self._reasoning_deltas.append(str(evt["delta"]))

        item = evt.get("item")
        if isinstance(item, dict) and item.get("type") in (
                "function_call", "custom_tool_call", "mcp_call"):
            self._call_ids.add(str(item.get("id") or item.get("call_id")
                                   or len(self._call_ids)))
        for ch in evt.get("choices") or []:
            for tc in ((ch or {}).get("delta") or {}).get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("id"):
                    self._call_ids.add(str(tc["id"]))
