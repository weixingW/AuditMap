"""Model gateway between the agent harness (Codex, Responses API), the auditor's checker (chat/completions) and one
OpenAI-compatible upstream server.

Beyond proxying it enforces per-question budgets, keeps token accounting, evicts old images, injects the map text,
applies trace rollbacks and the forced final answer, and optionally logs reasoning and requests.
"""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .ledger import (Budgets, LedgerRegistry, Usage, FORCED_ANSWER_INSTRUCTION)
from .responses_shim import (anthropic_blocks_to_items, error_sse,
                             filter_responses_tools,
                             responses_body, responses_to_anthropic,
                             synth_sse_stream)
from .images import MAX_LOCAL_IMAGES, cap_images, count_anthropic_images
from .upstream import (OPENAI_CHAT_PATH, OPENAI_RESPONSES_PATH,
                       UpstreamClient,
                       count_openai_chat_tool_calls,
                       OpenAIStreamUsage,
                       count_openai_responses_tool_calls, count_tool_uses,
                       usage_from_openai_chat,
                       usage_from_openai_responses, usage_from_response)

DEFAULT_SESSION = "default"



def _tool_footprint(tools) -> tuple[int, int, list[str]]:
    """(n_tools, approx tokens of the tool definitions at ~3.6 chars/token, names)."""
    if not tools:
        return 0, 0, []
    names = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        nm = t.get("name") or (t.get("function") or {}).get("name") or t.get("type")
        if t.get("type") == "namespace" and t.get("tools"):
            nm = f"{nm}({len(t['tools'])})"
        names.append(str(nm))
    return len(tools), int(len(json.dumps(tools)) / 3.6), names

def _count_openai_images(payload: dict[str, Any]) -> int:
    """Image parts in an OpenAI-shaped request (Responses or chat/completions)."""
    n = 0

    def walk(node: Any) -> None:
        nonlocal n
        if isinstance(node, dict):
            if node.get("type") in ("input_image", "image_url", "image"):
                n += 1
                return
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(payload.get("input") or [])
    walk(payload.get("messages") or [])
    return n


# Marks the injected map; stale copies are stripped so each request carries only the current one.
COGMAP_SENTINEL = "[[svh-cognitive-map]]"


COGMAP_TEXT_SENTINEL = "[[svh-cognitive-map-text]]"


def inject_cogmap_text(messages: list[dict[str, Any]], text: str) -> tuple[list[dict[str, Any]], bool]:
    """SVH_MAP_INJECT_TEXT=1: the current map as text in the last user turn, replacing any earlier copy."""
    if not text:
        return messages, False
    out: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            kept = [b for b in content if not (isinstance(b, dict) and b.get("type") == "text"
                                               and COGMAP_TEXT_SENTINEL in (b.get("text") or ""))]
            if not kept and content:
                continue
            msg = {**msg, "content": kept}
        out.append(msg)
    block = {"type": "text", "text": f"{COGMAP_TEXT_SENTINEL} Your cognitive map right now (shown every turn, always "
                                     f"current; map_view shows its frames):\n{text}"}
    last_user = next((i for i in range(len(out) - 1, -1, -1) if out[i].get("role") == "user"), None)
    if last_user is None:
        cut = len(out)
        while cut > 0 and out[cut - 1].get("role") == "system":
            cut -= 1
        out.insert(cut, {"role": "user", "content": [block]})
    else:
        prev = out[last_user].get("content")
        prev = [{"type": "text", "text": prev}] if isinstance(prev, str) and prev else (prev if isinstance(prev, list) else [])
        out[last_user] = {**out[last_user], "content": list(prev) + [block]}
    return out, True


def inject_cogmap(messages: list[dict[str, Any]], png: bytes | None
                  ) -> tuple[list[dict[str, Any]], bool]:
    """cogmap.inject: the current map image in the last user turn, replacing any earlier copy."""
    if not png:
        return messages, False

    out: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        # Strip the sentinel text and the image that follows it.
        kept, skip_next_image = [], False
        for b in content:
            is_dict = isinstance(b, dict)
            if is_dict and b.get("type") == "text" and COGMAP_SENTINEL in (b.get("text") or ""):
                skip_next_image = True
                continue
            if skip_next_image and is_dict and b.get("type") == "image":
                skip_next_image = False
                continue
            skip_next_image = False
            kept.append(b)
        # Drop messages left empty: an empty content list is rejected upstream.
        if kept:
            out.append({**msg, "content": kept})
        elif not content:
            out.append(msg)

    block = [
        {"type": "text",
         "text": f"{COGMAP_SENTINEL} Your cognitive map as it stands right now. It is shown to "
                 f"you every turn and is always up to date, so you never need to fetch it to "
                 f"see it. Reason from it."},
        {"type": "image",
         "source": {"type": "base64", "media_type": "image/png",
                    "data": base64.b64encode(png).decode()}},
    ]
    # Merge into the last user message rather than appending: appending can create two consecutive user turns or
    # follow a trailing system message, both of which the Messages API rejects.
    last_user = next((i for i in range(len(out) - 1, -1, -1)
                      if out[i].get("role") == "user"), None)
    if last_user is not None:
        prev = out[last_user].get("content")
        if isinstance(prev, str):
            prev = [{"type": "text", "text": prev}] if prev else []
        elif not isinstance(prev, list):
            prev = []
        out[last_user] = {**out[last_user], "content": list(prev) + block}
    else:
        # Insert before any trailing system messages so they still end the array.
        cut = len(out)
        while cut > 0 and out[cut - 1].get("role") == "system":
            cut -= 1
        out.insert(cut, {"role": "user", "content": block})
    return out, True


def plan_rollback(messages: list[dict[str, Any]], marker: str, text: str) -> dict | None:
    """Trace rollback plan: cut after the user message k whose tool result carries `marker`.

    Returns {"k", "n": len(messages), "marker", "text"} or None; messages[k+1:n] are cut from every later request.
    """
    if not marker:
        return None
    for k, m in enumerate(messages):
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        for b in m["content"]:
            if isinstance(b, dict) and b.get("type") == "tool_result" and marker in json.dumps(b.get("content")):
                return {"k": k, "n": len(messages), "marker": marker, "text": text}
    return None


def apply_rollback(messages: list[dict[str, Any]], st: dict) -> list[dict[str, Any]]:
    """The history with messages[k+1:n] cut and step A's tool result replaced by the rollback text.

    Codex resends its whole history every turn, so the same cut is applied to every later request.
    """
    k, n = int(st["k"]), int(st["n"])
    if len(messages) < n or k >= len(messages):
        return messages
    m = messages[k]
    content = []
    for b in m.get("content") or []:
        if isinstance(b, dict) and b.get("type") == "tool_result" and st["marker"] in json.dumps(b.get("content")):
            b = {**b, "content": [{"type": "text", "text": st["text"]}]}
        content.append(b)
    out: list[dict[str, Any]] = []
    for msg in messages[:k] + [{**m, "content": content}] + messages[n:]:
        if out and out[-1].get("role") == msg.get("role") and isinstance(out[-1].get("content"), list) \
                and isinstance(msg.get("content"), list):
            out[-1] = {**out[-1], "content": out[-1]["content"] + msg["content"]}
        else:
            out.append(msg)
    return out


def splice_branch(snapshot: list[dict[str, Any]], messages: list[dict[str, Any]], n0: int) -> list[dict[str, Any]]:
    """Rollback fork (SVH_ROLLBACK_FORK=1): the pre-rollback snapshot followed by the branch's turns after `n0`."""
    return list(snapshot) + list(messages[n0:])


def evict_images(messages: list[dict[str, Any]], keep_last_n_assistant: int,
                 chunk: int = 4) -> tuple[list[dict[str, Any]], int]:
    """Replace images before the last `keep_last_n_assistant` assistant turns with a placeholder.

    The cut moves only every `chunk` turns so the prompt prefix stays byte-identical (cacheable) in between; this keeps
    up to `chunk - 1` extra turns of images, never fewer. Returns (new_messages, n_evicted).
    """
    if keep_last_n_assistant <= 0:
        return messages, 0

    assistant_idxs = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(assistant_idxs) <= keep_last_n_assistant:
        return messages, 0
    # Quantised down, so the protected window is never evicted.
    n_evictable = len(assistant_idxs) - keep_last_n_assistant
    step = max(1, int(chunk))
    quantised = (n_evictable // step) * step
    if quantised <= 0:
        return messages, 0
    cut = assistant_idxs[quantised]

    out: list[dict[str, Any]] = []
    evicted = 0
    for i, msg in enumerate(messages):
        if i >= cut or not isinstance(msg.get("content"), list):
            out.append(msg)
            continue
        new_content = []
        for block in msg["content"]:
            if isinstance(block, dict) and block.get("type") == "image":
                evicted += 1
                new_content.append({
                    "type": "text",
                    "text": "[image evicted from context to stay within the token "
                            "budget; it was observed earlier in this investigation]",
                })
            elif (isinstance(block, dict) and block.get("type") == "tool_result"
                  and isinstance(block.get("content"), list)):
                inner = []
                for sub in block["content"]:
                    if isinstance(sub, dict) and sub.get("type") == "image":
                        evicted += 1
                        inner.append({"type": "text",
                                      "text": "[image evicted from context]"})
                    else:
                        inner.append(sub)
                nb = dict(block)
                nb["content"] = inner
                new_content.append(nb)
            else:
                new_content.append(block)
        nm = dict(msg)
        nm["content"] = new_content
        out.append(nm)
    return out, evicted


# Non-standard fields vLLM adds to Responses events; Codex's strict SSE parser rejects them.
_VLLM_EXTRA_FIELDS = ("input_messages", "output_messages")


def sanitise_responses_sse(chunk: bytes) -> bytes:
    """Delete vLLM's extra fields from the `data:` lines of one SSE chunk; partial JSON passes through untouched."""
    if b"input_messages" not in chunk and b"output_messages" not in chunk:
        return chunk
    out = []
    for line in chunk.split(b"\n"):
        if not line.startswith(b"data: "):
            out.append(line)
            continue
        try:
            obj = json.loads(line[6:])
        except Exception:                                              # noqa: BLE001
            out.append(line)
            continue

        def strip(node):
            if isinstance(node, dict):
                for f in _VLLM_EXTRA_FIELDS:
                    node.pop(f, None)
                for v in node.values():
                    strip(v)
            elif isinstance(node, list):
                for v in node:
                    strip(v)

        strip(obj)
        out.append(b"data: " + json.dumps(obj).encode())
    return b"\n".join(out)


def fold_developer_into_instructions(payload: dict[str, Any]) -> int:
    """Move Codex's `developer` messages into `instructions`.

    vLLM 0.18 rejects the `developer` role, and a `system` message cannot follow the one it builds from `instructions`.
    """
    items = payload.get("input")
    if not isinstance(items, list):
        return 0
    moved, kept = [], []
    for item in items:
        if isinstance(item, dict) and item.get("role") == "developer":
            content = item.get("content")
            if isinstance(content, str):
                moved.append(content)
            elif isinstance(content, list):
                moved.extend(str(c.get("text") or "") for c in content
                             if isinstance(c, dict) and c.get("type") in
                             ("input_text", "text", "output_text"))
        else:
            kept.append(item)
    if not moved:
        return 0
    payload["input"] = kept
    extra = "\n\n".join(t for t in moved if t.strip())
    base = str(payload.get("instructions") or "").strip()
    payload["instructions"] = f"{base}\n\n{extra}".strip() if base else extra
    return len(moved)


def fix_output_text_annotations(payload: dict[str, Any]) -> int:
    """Add `annotations: []` to echoed `output_text` parts: optional for OpenAI, required by vLLM."""
    n = 0
    for item in payload.get("input") or []:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "output_text" \
                    and part.get("annotations") is None:
                part["annotations"] = []
                n += 1
    return n


def ensure_image_detail(payload: dict[str, Any]) -> int:
    """Set `detail` on every Responses image part (required by vLLM 0.18, omitted by Codex). Returns the count."""
    n = 0
    for item in payload.get("input") or []:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_image" \
                    and not part.get("detail"):
                part["detail"] = "auto"
                n += 1
    return n


def apply_forced_answer(payload: dict[str, Any],
                        keep_tail_messages: int = 6,
                        map_text: str = "") -> dict[str, Any]:
    """Budget exhausted: strip tools, shrink the context to text (the full history may no longer fit) and demand a
    final answer. The map is passed as `map_text`, since the tool results and images that carried it are dropped.
    """
    p = dict(payload)
    p.pop("tools", None)
    p.pop("tool_choice", None)

    msgs = list(p.get("messages") or [])
    p["messages"] = _forced_messages(msgs, keep_tail_messages, map_text)
    return p


def _forced_messages(msgs: list[dict[str, Any]],
                     keep_tail: int,
                     map_text: str = "") -> list[dict[str, Any]]:
    """A valid message list for the forced turn: text only, alternating user/assistant, ending on the instruction.

    Rebuilt rather than sliced, because a slice can strand a mid-array system message where the API rejects it.
    """
    kept: list[tuple[str, str]] = []
    for m in msgs:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue                      # drop mid-array system directives
        text = _text_of(m.get("content"))
        if text:
            kept.append((role, text))

    if len(kept) > keep_tail + 1:
        omitted = len(kept) - keep_tail - 1
        kept = ([kept[0]]
                + [("user", f"[{omitted} earlier turns of tool use and reasoning "
                            "omitted for brevity]")]
                + kept[-keep_tail:])

    merged: list[tuple[str, str]] = []
    for role, text in kept:
        if merged and merged[-1][0] == role:
            merged[-1] = (role, merged[-1][1] + "\n" + text)
        else:
            merged.append((role, text))

    # The map goes before the instruction, in the final user turn.
    tail = ((map_text + "\n\n") if map_text else "") + FORCED_ANSWER_INSTRUCTION
    if merged and merged[-1][0] == "user":
        merged[-1] = ("user", merged[-1][1] + "\n\n" + tail)
    else:
        merged.append(("user", tail))

    if merged and merged[0][0] != "user":
        merged.insert(0, ("user", "(continuing an earlier investigation)"))

    return [{"role": r, "content": [{"type": "text", "text": t}]} for r, t in merged]


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for b in content:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            parts.append(b.get("text") or "")
        elif b.get("type") == "tool_use":
            parts.append(f"[called tool {b.get('name')}]")
        elif b.get("type") == "tool_result":
            inner = b.get("content")
            if isinstance(inner, list):
                t = " ".join(s.get("text", "") for s in inner
                             if isinstance(s, dict) and s.get("type") == "text")
                parts.append(f"[tool result: {t[:200]}]" if t.strip()
                             else "[tool result: images]")
            elif isinstance(inner, str):
                parts.append(f"[tool result: {inner[:200]}]")
    return "\n".join(x for x in parts if x).strip()


ENV_REASONING_DIR = "SVH_REASONING_DIR"


def _log_reasoning(session_id: str, reasoning: str, output_text: list[str],
                   calls: list[dict[str, str]]) -> None:
    """SVH_REASONING_DIR: append one call's reasoning, text and tool calls to <session>.jsonl. Never raises.

    Codex drops reasoning from its transcript, so this log is what the audit and the trace export read.
    """
    directory = os.environ.get(ENV_REASONING_DIR)
    if not directory or not (reasoning or output_text or calls):
        return
    try:
        os.makedirs(directory, exist_ok=True)
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in session_id)[:120]
        rec = {"session": session_id, "reasoning": reasoning,
               "text": "\n".join(t for t in output_text if t.strip()).strip(),
               "calls": calls, "t": time.time()}
        with open(os.path.join(directory, f"{safe}.jsonl"), "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:                                              # noqa: BLE001
        pass


ENV_REQUEST_DUMP_DIR = "SVH_REQUEST_DUMP_DIR"


def _safe_session(session_id: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in session_id)[:120]


def _images_to_refs(obj: Any, img_dir: str) -> Any:
    """A copy of `obj` with base64 images replaced by sha256 refs, the bytes written once to img_dir."""
    if isinstance(obj, list):
        return [_images_to_refs(x, img_dir) for x in obj]
    if not isinstance(obj, dict):
        return obj
    src = obj.get("source")
    if obj.get("type") == "image" and isinstance(src, dict) and src.get("type") == "base64":
        raw = base64.b64decode(src.get("data") or "")
        h = hashlib.sha256(raw).hexdigest()
        ext = str(src.get("media_type") or "image/jpeg").split("/")[-1]
        path = os.path.join(img_dir, h[:2], f"{h}.{ext}")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".tmp", "wb") as fh:
                fh.write(raw)
            os.replace(path + ".tmp", path)
        return {**obj, "source": {"type": "sha256", "media_type": src.get("media_type"), "sha256": h}}
    return {k: _images_to_refs(v, img_dir) for k, v in obj.items()}


def _refs_to_images(obj: Any, img_dir: str) -> Any:
    if isinstance(obj, list):
        return [_refs_to_images(x, img_dir) for x in obj]
    if not isinstance(obj, dict):
        return obj
    src = obj.get("source")
    if obj.get("type") == "image" and isinstance(src, dict) and src.get("type") == "sha256":
        h = src["sha256"]
        ext = str(src.get("media_type") or "image/jpeg").split("/")[-1]
        with open(os.path.join(img_dir, h[:2], f"{h}.{ext}"), "rb") as fh:
            data = base64.b64encode(fh.read()).decode()
        return {**obj, "source": {"type": "base64", "media_type": src.get("media_type"), "data": data}}
    return {k: _refs_to_images(v, img_dir) for k, v in obj.items()}


def _dump_request(session_id: str, request: dict, status: int, body: dict) -> None:
    """SVH_REQUEST_DUMP_DIR: append one call as the upstream received it (after all rewrites) and its reply.

    Images are stored once by content hash under img/. Never raises.
    """
    directory = os.environ.get(ENV_REQUEST_DUMP_DIR)
    if not directory:
        return
    try:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{_safe_session(session_id)}.jsonl")
        n = 0
        if os.path.exists(path):
            with open(path) as fh:
                n = sum(1 for _ in fh)
        rec = {"session": session_id, "call": n, "t": time.time(), "status": status,
               "request": _images_to_refs(request, os.path.join(directory, "img")),
               "response": {k: body.get(k) for k in ("content", "stop_reason", "usage")} if isinstance(body, dict)
               else body}
        with open(path, "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:                                              # noqa: BLE001
        pass


def load_request_dump(directory: str | os.PathLike, session_id: str) -> list[dict]:
    """The recorded calls of one session in order, with images re-inlined as base64."""
    directory = str(directory)
    path = os.path.join(directory, f"{_safe_session(session_id)}.jsonl")
    out = []
    with open(path) as fh:
        for line in fh:
            rec = json.loads(line)
            rec["request"] = _refs_to_images(rec["request"], os.path.join(directory, "img"))
            out.append(rec)
    return out


def _is_loopback(host: str | None) -> bool:
    try:
        ip = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


class LoopbackOnly:
    """ASGI middleware: 403 for non-loopback peers (the gateway has no auth); use `ssh -L` for remote access."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] in ("http", "websocket"):
            client = scope.get("client")
            if not (client and _is_loopback(client[0])):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                    return
                await JSONResponse(
                    {"error": {"type": "forbidden",
                               "message": "the gateway serves loopback clients only; reach it through an SSH "
                                          "tunnel"}}, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(budgets: Budgets | None = None, eviction_turns: int = 2,
               eviction_chunk: int = 4,
               default_max_tokens: int = 32000,
               responses_allowed_namespaces: set[str] | None = None,
               responses_allowed_tools: set[str] | None = None,
               trajectory_sink=None) -> FastAPI:
    app = FastAPI(title="svh-gateway")
    app.add_middleware(LoopbackOnly)
    app.state.client = UpstreamClient()
    app.state.budgets = budgets or Budgets()
    app.state.registry = LedgerRegistry(app.state.budgets)
    app.state.eviction_turns = eviction_turns
    app.state.eviction_chunk = eviction_chunk
    # Messages requires max_tokens, which Codex does not send.
    app.state.default_max_tokens = default_max_tokens
    # Responses tool allowlists; None means no filtering.
    app.state.responses_allowed_namespaces = responses_allowed_namespaces
    app.state.responses_allowed_tools = responses_allowed_tools
    app.state.sink = trajectory_sink       # callable(dict) -> None, for per-call logging
    # session_id -> map.png (image injection) and map.json (map text, rollbacks, forced turn), set by the adapter.
    app.state.cogmap_png: dict[str, str] = {}
    app.state.cogmap_json: dict[str, str] = {}
    # session_id -> the rollback cut in force ({"k", "n", "marker", "text"}) or {"skipped": why}.
    app.state.rollbacks: dict[str, dict] = {}
    app.state.branches: dict[str, dict] = {}      # rollback fork: session -> {"messages": snapshot, "n0": int | None}
    # A rollback.json older than the map registration is left over from an earlier run of the same question.
    app.state.cogmap_registered_at: dict[str, float] = {}

    def _cogmap_bytes(session_id: str) -> bytes | None:
        path = app.state.cogmap_png.get(session_id)
        return _read_cogmap_png(path) if path else None

    def _branch_for(session_id: str, msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        br = app.state.branches.get(session_id)
        if br is None:
            return msgs
        if br["n0"] is None:
            br["n0"] = len(msgs)
        return splice_branch(br["messages"], msgs, br["n0"])

    def _rollback_for(session_id: str, msgs: list[dict[str, Any]], led, now: float) -> list[dict[str, Any]]:
        """Apply the rollback the audit requested in rollback.json beside the session's map.json.

        Decided once, on the first request that sees the file: skipped past 75% of any budget, otherwise the cut is
        planned here and reused on every later request. The decision is written to rollback_applied.json.
        """
        st = app.state.rollbacks.get(session_id)
        if st is None:
            js = app.state.cogmap_json.get(session_id)
            p = Path(js).parent / "rollback.json" if js else None
            if p is None or not p.exists() \
                    or p.stat().st_mtime < app.state.cogmap_registered_at.get(session_id, 0.0) - 2.0:
                # 2 s of slack for the coarse file-time clock.
                return msgs
            try:
                req = json.loads(p.read_text())
            except Exception:                                           # noqa: BLE001
                return msgs
            b = led.budgets
            late = (led.tool_calls >= 0.75 * b.max_tool_calls
                    or led.elapsed(now) >= 0.75 * b.max_wall_clock_seconds
                    or led.usage.raw_total >= 0.75 * b.max_raw_tokens)
            text = str(req.get("replacement") or "")
            mt = _cogmap_text(session_id)
            if mt:
                text += "\n\n" + mt
            plan = None if late else plan_rollback(msgs, str(req.get("marker") or ""), text)
            st = plan or {"skipped": "late in the budget" if late else "step A not in the history"}
            app.state.rollbacks[session_id] = st
            if plan is not None:
                # Rollback fork: save the uncut history and the budget spent, for a replayed no-rollback branch.
                try:
                    u = led.usage
                    p.with_name("rollback_snapshot.json").write_text(json.dumps({
                        "messages": msgs,
                        "usage": {"model_calls": led.model_calls, "tool_calls": led.tool_calls,
                                  "elapsed_seconds": led.elapsed(now), "input_tokens": u.input_tokens,
                                  "output_tokens": u.output_tokens, "cache_read_tokens": u.cache_read_tokens,
                                  "cache_write_tokens": u.cache_write_tokens, "thinking_tokens": u.thinking_tokens}}))
                except (OSError, TypeError, ValueError):
                    pass
            try:
                p.with_name("rollback_applied.json").write_text(json.dumps({
                    "applied": plan is not None, "reason": st.get("skipped"),
                    "k": st.get("k"), "n": st.get("n"),
                    "dropped_messages": (st["n"] - st["k"] - 1) if plan else 0,
                    "tool_calls": led.tool_calls, "elapsed_seconds": round(led.elapsed(now), 1),
                    "marker": req.get("marker"), "text_chars": len(text)}))
            except OSError:
                pass
        if "k" not in st:
            return msgs
        return apply_rollback(msgs, st)

    def _cogmap_text(session_id: str, max_chars: int = 9000, pairwise: bool = True) -> str:
        """The map as text, or "" on any error."""
        path = app.state.cogmap_json.get(session_id)
        if not path:
            return ""
        try:
            from ..cogmap.serialize import map_as_text
            return map_as_text(path, max_chars=max_chars, pairwise=pairwise)
        except Exception:                                              # noqa: BLE001
            return ""

    @app.get("/healthz")
    async def healthz():
        """Liveness plus the eviction and budget settings; scripts/run_harness.py refuses to start on a mismatch."""
        return {"ok": True, "endpoint": app.state.client.base_url,
                "image_eviction_turns": app.state.eviction_turns,
                "image_eviction_chunk": app.state.eviction_chunk,
                "budgets": {
                    "max_tool_calls": app.state.budgets.max_tool_calls,
                    "max_wall_clock_seconds": app.state.budgets.max_wall_clock_seconds,
                    "max_raw_tokens": app.state.budgets.max_raw_tokens,
                    "max_billed_equivalent_tokens":
                        app.state.budgets.max_billed_equivalent_tokens,
                }}

    @app.get("/sessions")
    async def sessions():
        return {"sessions": app.state.registry.all_snapshots(time.monotonic())}

    @app.get("/sessions/{session_id}")
    async def session(session_id: str):
        led = app.state.registry.get(session_id)
        if led is None:
            return JSONResponse({"error": "unknown session"}, status_code=404)
        return led.snapshot(time.monotonic())

    @app.post("/sessions/{session_id}/cogmap")
    async def register_cogmap(session_id: str, request: Request):
        """Register this session's map files."""
        body = await request.json()
        png = (body or {}).get("png") or ""
        js = (body or {}).get("json") or ""
        if png:
            app.state.cogmap_png[session_id] = str(png)
        else:
            app.state.cogmap_png.pop(session_id, None)
        # Independent of the png, which is sent only when image injection is on.
        if js:
            app.state.cogmap_json[session_id] = str(js)
            app.state.cogmap_registered_at[session_id] = time.time()
        else:
            app.state.cogmap_json.pop(session_id, None)
        return {"session": session_id,
                "cogmap_png": app.state.cogmap_png.get(session_id),
                "cogmap_json": app.state.cogmap_json.get(session_id)}

    @app.post("/sessions/{session_id}/branch")
    async def branch(session_id: str, request: Request):
        """Rollback fork: make `session_id` a no-rollback replay of rollback_snapshot.json, with its budget."""
        body = await request.json()
        try:
            snap = json.loads(Path(str(body.get("snapshot") or "")).read_text())
        except (OSError, ValueError) as exc:
            return JSONResponse({"error": f"no snapshot: {exc}"}, status_code=400)
        now = time.monotonic()
        led = app.state.registry.get_or_create(session_id, now)
        u = snap.get("usage") or {}
        led.model_calls, led.tool_calls = int(u.get("model_calls", 0)), int(u.get("tool_calls", 0))
        led.usage = Usage(input_tokens=int(u.get("input_tokens", 0)), output_tokens=int(u.get("output_tokens", 0)),
                          cache_read_tokens=int(u.get("cache_read_tokens", 0)),
                          cache_write_tokens=int(u.get("cache_write_tokens", 0)),
                          thinking_tokens=int(u.get("thinking_tokens", 0)))
        led.started_at = now - float(u.get("elapsed_seconds", 0.0))
        app.state.branches[session_id] = {"messages": snap.get("messages") or [], "n0": None}
        return {"branch": session_id, "messages": len(app.state.branches[session_id]["messages"]),
                "inherited": u}

    @app.post("/sessions/{session_id}/reset")
    async def reset(session_id: str):
        app.state.registry.reset(session_id)
        # Session ids repeat across runs, so clear the map registrations too.
        app.state.cogmap_png.pop(session_id, None)
        app.state.cogmap_json.pop(session_id, None)
        app.state.rollbacks.pop(session_id, None)
        app.state.branches.pop(session_id, None)
        return {"reset": session_id}

    # --- OpenAI-shaped surfaces: Codex uses /responses, the checker /chat/completions; all share the ledger.
    async def _responses_via_anthropic(payload: dict, session_id: str, led, now: float,
                                       force: bool, reason: str | None):
        """Serve a Responses request through the upstream's Messages API, applying the history rewrites."""
        model = str(payload.get("model") or "")
        ant, name_map, notes = responses_to_anthropic(
            payload, int(app.state.default_max_tokens),
            allow_namespaces=app.state.responses_allowed_namespaces,
            allow_tools=app.state.responses_allowed_tools)
        ant["model"] = model

        msgs = _rollback_for(session_id, _branch_for(session_id, ant.get("messages") or []), led, now)
        msgs, injected = inject_cogmap(msgs, _cogmap_bytes(session_id))
        text_injected = False
        if os.environ.get("SVH_MAP_INJECT_TEXT") == "1":
            msgs, text_injected = inject_cogmap_text(msgs, _cogmap_text(
                session_id, max_chars=16000, pairwise=os.environ.get("SVH_MAP_INJECT_PAIRWISE", "1") != "0"))
        msgs, n_evicted = evict_images(msgs, app.state.eviction_turns,
                                      app.state.eviction_chunk)
        if model in (getattr(app.state.client, "local_models", None) or set()):
            msgs, n_capped = cap_images(msgs, MAX_LOCAL_IMAGES)
            n_evicted += n_capped
        ant["messages"] = msgs
        if force:
            ant = apply_forced_answer(ant, map_text=_cogmap_text(session_id))
        ant.pop("stream", None)   # upstream is called unary; the SSE is synthesised

        wants_stream = bool(payload.get("stream"))
        in_n, in_tok, in_names = _tool_footprint(payload.get("tools"))
        meta = {"session_id": session_id, "forced": force, "surface": "responses->anthropic",
                "images_evicted": n_evicted, "budget_reason": reason,
                "shim_notes": notes,
                # After injection and eviction: what the model actually got.
                "images_in_request": count_anthropic_images(ant.get("messages") or []),
                "cogmap_injected": injected, "cogmap_text_injected": text_injected,
                "rollback": "k" in (app.state.rollbacks.get(session_id) or {}),
                "n_tools_in": in_n, "tools_in": in_names,
                "n_tools": len(ant.get("tools") or []),
                "tool_def_tokens": int(len(json.dumps(ant.get("tools") or [])) / 3.6),
                "tools_offered": [t.get("name") for t in (ant.get("tools") or [])]}

        async def run() -> tuple[int, dict, list[dict], dict]:
            status, body = await app.state.client.messages(ant)
            _dump_request(session_id, ant, status, body)
            if status >= 400:
                return status, body, [], {}
            u = usage_from_response(body)
            led.record_response(Usage(**u), count_tool_uses(body))
            items = anthropic_blocks_to_items(body.get("content") or [], name_map)
            # The thinking blocks are dropped from Codex's reply, so log them here.
            _think, _text, _calls = [], [], []
            for _b in (body.get("content") or []):
                if not isinstance(_b, dict):
                    continue
                if _b.get("type") in ("thinking", "redacted_thinking"):
                    if _b.get("thinking"):
                        _think.append(str(_b["thinking"]))
                elif _b.get("type") == "text":
                    if _b.get("text"):
                        _text.append(str(_b["text"]))
                elif _b.get("type") == "tool_use":
                    _calls.append({"name": str(_b.get("name") or ""),
                                   "arguments": json.dumps(_b.get("input") or {},
                                                           ensure_ascii=False)})
            _log_reasoning(session_id, "\n".join(_think).strip(), _text, _calls)
            led.call_log.append({"status": status, **meta,
                                 "input_tokens": u["input_tokens"],
                                 "output_tokens": u["output_tokens"],
                                 "cache_read_tokens": u["cache_read_tokens"],
                                 "thinking_tokens": u["thinking_tokens"],
                                 "context_tokens": (u["input_tokens"]
                                                    + u["cache_read_tokens"]
                                                    + u["cache_write_tokens"])})
            return status, body, items, u

        if not wants_stream:
            status, body, items, u = await run()
            if status >= 400:
                return JSONResponse(body, status_code=status)
            return JSONResponse(responses_body(items, model, u))

        async def relay():
            status, body, items, u = await run()
            if status >= 400:
                if force:
                    led.forced_error = json.dumps(body)[:400]
                yield error_sse(json.dumps(body.get("error") or body)[:300])
                return
            frames = synth_sse_stream(items, model, u)
            if force:
                led.forced_sse = b"".join(frames)
            for f in frames:
                yield f

        return StreamingResponse(relay(), media_type="text/event-stream")

    async def _openai_passthrough(request: Request, session_id: str, path: str,
                                  usage_fn, tool_fn):
        now = time.monotonic()
        payload = await request.json()
        led = app.state.registry.get_or_create(session_id, now)

        allowed, force, reason = led.admit(now)

        # Models in SVH_LOCAL_MODELS take the Responses->Messages route (namespaced MCP tools); others pass through.
        _model_in = str(payload.get("model") or "")
        anthropic_on_responses = (
            path == OPENAI_RESPONSES_PATH
            and _model_in in (app.state.client.local_models or set()))

        if not allowed:
            # Replay the forced answer rather than erroring, which Codex would report as its final output.
            if anthropic_on_responses and led.forced_sse and payload.get("stream"):
                led.replays_served += 1
                sse_bytes = led.forced_sse

                async def _replay():
                    yield sse_bytes

                return StreamingResponse(_replay(), media_type="text/event-stream")
            return JSONResponse(
                {"error": {"type": "budget_exhausted", "code": "budget_exhausted",
                           "message": reason or "closed"}}, status_code=429)

        if anthropic_on_responses:
            return await _responses_via_anthropic(payload, session_id, led, now,
                                                  force, reason)

        n_detail = 0
        # vLLM fixups, only for models in SVH_LOCAL_MODELS; counts are recorded in the call log.
        n_role = n_annot = 0
        is_local = str(payload.get("model") or "") in (app.state.client.local_models or set())
        if is_local:
            n_role = fold_developer_into_instructions(payload)
            n_annot = fix_output_text_annotations(payload)
            if path == OPENAI_RESPONSES_PATH:
                n_detail = ensure_image_detail(payload)

        # Some servers reject the older `max_tokens` on chat/completions.
        if path == OPENAI_CHAT_PATH and "max_tokens" in payload:
            payload.setdefault("max_completion_tokens", payload.pop("max_tokens"))
        tools_withheld: list[str] = []
        n_tools, tool_def_tokens, tools_offered = _tool_footprint(payload.get("tools"))
        n_images_in_request = _count_openai_images(payload)
        if path == OPENAI_RESPONSES_PATH and payload.get("tools"):
            payload["tools"], tools_withheld = filter_responses_tools(
                payload["tools"], app.state.responses_allowed_namespaces,
                app.state.responses_allowed_tools)


        meta = {"session_id": session_id, "forced": force, "budget_reason": reason,
                "surface": path,
                "tools_withheld": tools_withheld, "tools_offered": tools_offered,
                "n_tools": n_tools, "tool_def_tokens": tool_def_tokens,
                "images_in_request": n_images_in_request,
                "image_detail_filled": n_detail, "developer_msgs_folded": n_role,
                "output_text_annotations_added": n_annot}

        local_upstream = str(payload.get("model") or "") in (
            app.state.client.local_models or set())

        if payload.get("stream"):
            acc = OpenAIStreamUsage(usage_fn)

            async def relay():
                async for kind, chunk in app.state.client.stream_path(path, payload):
                    if kind == "error":
                        yield b"data: " + chunk + b"\n\n"
                        return
                    acc.feed(chunk)
                    yield sanitise_responses_sse(chunk) if local_upstream else chunk
                # Streamed usage must be recorded here, or the budgets are never enforced.
                led.record_response(Usage(**acc.usage), acc.tool_calls)
                _log_reasoning(session_id, acc.reasoning, acc.output_text, acc.calls)
                led.call_log.append({"status": 200, "streamed": True, **meta,
                                     "input_tokens": acc.usage["input_tokens"],
                                     "output_tokens": acc.usage["output_tokens"],
                                     "cache_read_tokens": acc.usage["cache_read_tokens"],
                                     "thinking_tokens": acc.usage["thinking_tokens"],
                                     "context_tokens": (acc.usage["input_tokens"]
                                                        + acc.usage["cache_read_tokens"]
                                                        + acc.usage["cache_write_tokens"])})
                if app.state.sink:
                    app.state.sink({"kind": "model_call", "streamed": True, **meta,
                                    "usage": led.snapshot(time.monotonic())})

            return StreamingResponse(relay(), media_type="text/event-stream")

        status, body = await app.state.client.post_path(path, payload)
        if status < 400:
            led.record_response(Usage(**usage_fn(body)), tool_fn(body))
            _r, _t, _c = [], [], []
            for _item in (body.get("output") or []) if isinstance(body, dict) else []:
                if not isinstance(_item, dict):
                    continue
                if _item.get("type") == "reasoning":
                    _r += [str(p.get("text")) for p in (_item.get("content") or [])
                           if isinstance(p, dict) and p.get("text")]
                elif _item.get("type") == "message":
                    _t += [str(p.get("text")) for p in (_item.get("content") or [])
                           if isinstance(p, dict) and p.get("text")]
                elif _item.get("type") in ("function_call", "custom_tool_call", "mcp_call"):
                    _c.append({"name": str(_item.get("name") or ""),
                               "arguments": str(_item.get("arguments") or "")})
            _log_reasoning(session_id, "\n".join(x for x in _r if x.strip()).strip(), _t, _c)
        if app.state.sink:
            app.state.sink({"kind": "model_call", "status": status, **meta,
                            "usage": led.snapshot(now)})
        return JSONResponse(body, status_code=status)

    @app.post("/openai/v1/responses")
    @app.post("/v1/responses")
    async def openai_responses(request: Request,
                               x_svh_session: str | None = Header(default=None)):
        return await _openai_passthrough(
            request, x_svh_session or DEFAULT_SESSION, OPENAI_RESPONSES_PATH,
            usage_from_openai_responses, count_openai_responses_tool_calls)

    @app.post("/s/{session}/openai/v1/responses")
    @app.post("/s/{session}/v1/responses")
    async def openai_responses_scoped(session: str, request: Request):
        return await _openai_passthrough(
            request, session, OPENAI_RESPONSES_PATH,
            usage_from_openai_responses, count_openai_responses_tool_calls)

    @app.post("/openai/v1/chat/completions")
    @app.post("/v1/chat/completions")
    async def openai_chat(request: Request,
                          x_svh_session: str | None = Header(default=None)):
        return await _openai_passthrough(
            request, x_svh_session or DEFAULT_SESSION, OPENAI_CHAT_PATH,
            usage_from_openai_chat, count_openai_chat_tool_calls)

    @app.post("/s/{session}/openai/v1/chat/completions")
    @app.post("/s/{session}/v1/chat/completions")
    async def openai_chat_scoped(session: str, request: Request):
        return await _openai_passthrough(
            request, session, OPENAI_CHAT_PATH,
            usage_from_openai_chat, count_openai_chat_tool_calls)

    @app.on_event("shutdown")
    async def _shutdown():
        await app.state.client.aclose()

    return app


# Per-image side limit some Messages servers apply to many-image requests.
MAX_IMAGE_SIDE = 2000


def _read_cogmap_png(path: str) -> bytes | None:
    """The map PNG downscaled to MAX_IMAGE_SIDE, or None if missing, partially written or unreadable."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) <= 1024:
        return None

    try:
        from io import BytesIO

        from PIL import Image
        im = Image.open(BytesIO(data))
        w, h = im.size
        if w <= MAX_IMAGE_SIDE and h <= MAX_IMAGE_SIDE:
            return data
        k = min(MAX_IMAGE_SIDE / w, MAX_IMAGE_SIDE / h)
        im = im.convert("RGB").resize((max(1, int(w * k)), max(1, int(h * k))), Image.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:                                                  # noqa: BLE001
        return None


def _budgets_from_config() -> tuple[Budgets, int, int, set[str], set[str]]:
    """Budgets, eviction, max_tokens and tool allowlists from SVH_CONFIG (default configs/default.yaml)."""
    import os
    import yaml
    path = os.environ.get("SVH_CONFIG",
                          str(Path(__file__).resolve().parents[2]
                              / "configs/default.yaml"))
    try:
        cfg = yaml.safe_load(open(path))
        b = cfg["budgets"]
        return (Budgets(
            max_tool_calls=int(b["max_tool_calls"]),
            max_wall_clock_seconds=int(b["max_wall_clock_seconds"]),
            max_raw_tokens=int(b["max_raw_tokens"]),
            max_billed_equivalent_tokens=int(b["max_billed_equivalent_tokens"]),
        ), int(b.get("image_eviction_turns", 2)),
                int(b.get("image_eviction_chunk", 4)),
                int(cfg["model"]["max_tokens"]),
                set(cfg.get("tools", {}).get("responses_allowed_namespaces") or []),
                set(cfg.get("tools", {}).get("responses_allowed_tools") or []))
    except Exception as e:                                             # noqa: BLE001
        raise RuntimeError(f"gateway could not load budgets from {path}: {e}") from e


_BUDGETS, _EVICTION, _EVICT_CHUNK, _MAX_TOKENS, _NS_ALLOW, _TOOL_ALLOW = _budgets_from_config()
app = create_app(budgets=_BUDGETS, eviction_turns=_EVICTION,
                 eviction_chunk=_EVICT_CHUNK,
                 default_max_tokens=_MAX_TOKENS,
                 responses_allowed_namespaces=_NS_ALLOW,
                 responses_allowed_tools=_TOOL_ALLOW)
