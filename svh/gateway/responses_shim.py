"""Translate the OpenAI Responses protocol (the only one Codex speaks) to Anthropic-style Messages, which vLLM serves.

Codex advertises an MCP server as one `namespace` tool and dispatches calls on a separate `namespace` field, so
namespaced tools are flattened to `<namespace>__<tool>` on the way out and restored on the way back.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

# Reversed by lookup, never by splitting: namespace names contain "__" themselves.
NS_SEP = "__"

_UNSUPPORTED_TOOL_TYPES = {"web_search", "image_generation", "computer_use",
                           "local_shell", "code_interpreter", "tool_search"}


# --- request: Responses -> Anthropic Messages -------------------------------------

def flatten_tools(tools: list[Any],
                  allow_namespaces: set[str] | None = None,
                  allow_tools: set[str] | None = None
                  ) -> tuple[list[dict], dict[str, tuple[str | None, str]], list[str]]:
    """Flatten Responses tools into Messages tools, applying the tool allowlists.

    Returns (anthropic_tools, name_map, dropped); name_map maps a flat name to (namespace or None, tool name).
    The allowlists are enforced here because Codex cannot be configured to drop its native tools.
    """
    out: list[dict] = []
    name_map: dict[str, tuple[str | None, str]] = {}
    dropped: list[str] = []

    def add(ns: str | None, spec: dict) -> None:
        name = spec.get("name")
        if not name:
            return
        if ns is not None:
            if allow_namespaces is not None and ns not in allow_namespaces:
                dropped.append(f"{ns}/{name}")
                return
        elif allow_tools is not None and name not in allow_tools:
            dropped.append(str(name))
            return
        flat = f"{ns}{NS_SEP}{name}" if ns else name
        params = spec.get("parameters")
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        out.append({"name": flat,
                    "description": spec.get("description") or "",
                    "input_schema": params})
        name_map[flat] = (ns, name)

    for t in tools or []:
        if not isinstance(t, dict):
            continue
        ttype = t.get("type")
        if ttype == "namespace":
            ns = t.get("name")
            for sub in t.get("tools") or []:
                if isinstance(sub, dict):
                    add(ns, sub)
        elif ttype == "function":
            add(None, t)
        else:
            dropped.append(str(ttype))
    return out, name_map, dropped


def filter_responses_tools(tools: list[Any],
                           allow_namespaces: set[str] | None,
                           allow_tools: set[str] | None
                           ) -> tuple[list[Any], list[str]]:
    """The `flatten_tools` policy for the untranslated Responses passthrough path."""
    if allow_namespaces is None and allow_tools is None:
        return tools, []
    kept, dropped = [], []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        ttype, name = t.get("type"), t.get("name")
        if ttype == "namespace":
            if allow_namespaces is not None and name in allow_namespaces:
                kept.append(t)
            else:
                dropped.append(str(name))
        elif ttype == "function":
            if allow_tools is not None and name in allow_tools:
                kept.append(t)
            else:
                dropped.append(str(name))
        else:
            dropped.append(str(ttype))
    return kept, dropped


def _data_uri_to_anthropic_image(url: str) -> dict | None:
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    try:
        header, b64 = url.split(",", 1)
    except ValueError:
        return None
    media_type = header[5:].split(";")[0] or "image/jpeg"
    return {"type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": b64}}


def _parts_to_anthropic(parts: Any, for_tool_result: bool = False) -> list[dict]:
    if isinstance(parts, str):
        return [{"type": "text", "text": parts}] if parts else []
    blocks: list[dict] = []
    for p in parts or []:
        if not isinstance(p, dict):
            continue
        ptype = p.get("type")
        if ptype in ("input_text", "output_text", "text", "summary_text"):
            txt = p.get("text") or ""
            if txt:
                blocks.append({"type": "text", "text": txt})
        elif ptype in ("input_image", "image"):
            img = _data_uri_to_anthropic_image(p.get("image_url") or "")
            if img:
                blocks.append(img)
            else:
                blocks.append({"type": "text",
                               "text": "[image omitted: not an inline data URI]"})
    return blocks


def responses_to_anthropic(payload: dict[str, Any], default_max_tokens: int,
                           allow_namespaces: set[str] | None = None,
                           allow_tools: set[str] | None = None
                           ) -> tuple[dict[str, Any], dict[str, tuple[str | None, str]],
                                      list[str]]:
    """Returns (anthropic_payload, name_map, notes)."""
    notes: list[str] = []
    system_chunks: list[str] = []
    if payload.get("instructions"):
        system_chunks.append(str(payload["instructions"]))

    messages: list[dict] = []

    def push(role: str, blocks: list[dict]) -> None:
        if not blocks:
            return
        # Messages requires alternating roles; Codex emits same-role items in a row.
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": list(blocks)})

    for it in payload.get("input") or []:
        if not isinstance(it, dict):
            continue
        itype = it.get("type")

        if itype == "message":
            role = it.get("role") or "user"
            blocks = _parts_to_anthropic(it.get("content"))
            if role == "developer" or role == "system":
                # Messages has no developer role: fold it into the system prompt.
                text = "\n".join(b["text"] for b in blocks if b.get("type") == "text")
                if text:
                    system_chunks.append(text)
                imgs = [b for b in blocks if b.get("type") != "text"]
                if imgs:
                    push("user", imgs)
            else:
                push("assistant" if role == "assistant" else "user", blocks)

        elif itype == "function_call":
            args = it.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except Exception:                                       # noqa: BLE001
                    args = {"_raw": args}
            if not isinstance(args, dict):
                args = {}
            ns = it.get("namespace")
            name = it.get("name") or "tool"
            flat = f"{ns}{NS_SEP}{name}" if ns else name
            push("assistant", [{"type": "tool_use",
                                "id": it.get("call_id") or it.get("id") or "call",
                                "name": flat, "input": args}])

        elif itype in ("function_call_output", "custom_tool_call_output"):
            blocks = _parts_to_anthropic(it.get("output"), for_tool_result=True)
            if not blocks:
                blocks = [{"type": "text", "text": "(no output)"}]
            push("user", [{"type": "tool_result",
                           "tool_use_id": it.get("call_id") or "call",
                           "content": blocks}])

        elif itype == "reasoning":
            # Messages has no field for OpenAI reasoning items.
            continue
        else:
            notes.append(f"input item dropped: {itype}")

    # Anthropic requires a non-empty message list starting with a user turn.
    if not messages:
        messages = [{"role": "user", "content": [{"type": "text", "text": "Continue."}]}]
    if messages[0]["role"] != "user":
        messages.insert(0, {"role": "user",
                            "content": [{"type": "text", "text": "Continue."}]})

    tools, name_map, dropped_tools = flatten_tools(
        payload.get("tools") or [], allow_namespaces, allow_tools)
    if dropped_tools:
        notes.append("tools withheld: " + ",".join(sorted(set(dropped_tools))))

    out: dict[str, Any] = {
        "model": payload.get("model"),
        "max_tokens": int(payload.get("max_output_tokens") or default_max_tokens),
        "messages": messages,
    }
    if system_chunks:
        out["system"] = "\n\n".join(system_chunks)
    if tools:
        out["tools"] = tools
        tc = payload.get("tool_choice")
        if tc in (None, "auto"):
            out["tool_choice"] = {"type": "auto"}
        elif tc == "required":
            out["tool_choice"] = {"type": "any"}
        elif tc == "none":
            out.pop("tool_choice", None)
    if payload.get("stream"):
        out["stream"] = True
    return out, name_map, notes


# --- response: Anthropic -> Responses ---------------------------------------------

def _rid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def anthropic_blocks_to_items(content: list[Any],
                              name_map: dict[str, tuple[str | None, str]]
                              ) -> list[dict]:
    items: list[dict] = []
    for b in content or []:
        if not isinstance(b, dict):
            continue
        btype = b.get("type")
        if btype == "text":
            txt = b.get("text") or ""
            if txt:
                items.append({"type": "message", "id": _rid("msg"),
                              "role": "assistant", "status": "completed",
                              "content": [{"type": "output_text", "text": txt,
                                           "annotations": []}]})
        elif btype == "tool_use":
            flat = b.get("name") or ""
            ns, orig = name_map.get(flat, (None, flat))
            item = {"type": "function_call", "id": _rid("fc"),
                    "call_id": b.get("id") or _rid("call"),
                    "name": orig,
                    "arguments": json.dumps(b.get("input") or {})}
            if ns:
                item["namespace"] = ns
            items.append(item)
        # thinking blocks are logged by the gateway instead (SVH_REASONING_DIR).
    return items


def usage_to_responses(usage: dict[str, Any]) -> dict[str, Any]:
    inp = int(usage.get("input_tokens") or 0)
    cr = int(usage.get("cache_read_tokens") or 0)
    cw = int(usage.get("cache_write_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    total_in = inp + cr + cw
    return {"input_tokens": total_in,
            "input_tokens_details": {"cached_tokens": cr},
            "output_tokens": out,
            "output_tokens_details": {
                "reasoning_tokens": int(usage.get("thinking_tokens") or 0)},
            "total_tokens": total_in + out}


def responses_body(items: list[dict], model: str, usage: dict[str, Any],
                   resp_id: str | None = None, status: str = "completed") -> dict:
    return {"id": resp_id or _rid("resp"), "object": "response",
            "created_at": int(time.time()), "status": status, "model": model,
            "output": items, "usage": usage_to_responses(usage),
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}


def sse(event: str, obj: dict) -> bytes:
    return (f"event: {event}\ndata: " + json.dumps(obj) + "\n\n").encode()


def synth_sse_stream(items: list[dict], model: str, usage: dict[str, Any],
                     resp_id: str | None = None) -> list[bytes]:
    """The minimal Responses SSE sequence Codex accepts for a completed turn."""
    rid = resp_id or _rid("resp")
    base = {"id": rid, "object": "response", "created_at": int(time.time()),
            "status": "in_progress", "model": model, "output": []}
    frames = [sse("response.created", {"type": "response.created", "response": base})]
    for i, item in enumerate(items):
        frames.append(sse("response.output_item.added",
                          {"type": "response.output_item.added",
                           "output_index": i, "item": item}))
        if item.get("type") == "message":
            text = "".join(c.get("text") or ""
                           for c in item.get("content") or [])
            if text:
                frames.append(sse("response.output_text.delta",
                                  {"type": "response.output_text.delta",
                                   "output_index": i, "item_id": item.get("id"),
                                   "content_index": 0, "delta": text}))
        frames.append(sse("response.output_item.done",
                          {"type": "response.output_item.done",
                           "output_index": i, "item": item}))
    frames.append(sse("response.completed",
                      {"type": "response.completed",
                       "response": responses_body(items, model, usage, rid)}))
    return frames


def error_sse(message: str, kind: str = "server_error") -> bytes:
    return sse("response.failed",
               {"type": "response.failed",
                "response": {"id": _rid("resp"), "object": "response",
                             "status": "failed",
                             "error": {"code": kind, "message": message}}})
