#!/usr/bin/env python3
"""Export SFT rows from the gateway's request dumps of a teacher collection run.

Each row is one model call of a correctly answered episode: the context exactly as the model received it (via vLLM's
own Anthropic-to-OpenAI conversion) and the reply as the only supervised turn. Whole episodes go to train.jsonl or
val.jsonl by a hash of the question id.

    python export_traces.py --run-dir RUN --out DATA
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics as st
import sys
import zlib
from datetime import datetime
from pathlib import Path

# Scored by MRA, as svh.bench.score.NUMERICAL_TASKS; multiple-choice episodes need a score of 1.0.
NUMERIC = {"object_abs_distance", "object_counting", "object_size_estimation", "room_size_estimation"}
SLACK_S = 5.0                                   # tolerance between dump timestamps and the episode clock, seconds


def _ts(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def select_episodes(episodes_dir: str | os.PathLike, min_num: float = 0.5) -> dict[str, dict]:
    """qid -> trajectory record, for the episodes whose calls become training rows."""
    out = {}
    for f in glob.glob(os.path.join(str(episodes_dir), "*__q*.json")):
        try:
            ep = json.load(open(f))
        except Exception:                                         # noqa: BLE001
            continue
        score = float(ep.get("score") or 0)
        need = min_num if ep.get("question_type") in NUMERIC else 1.0
        if score < need or ep.get("error") not in (None, "", "None"):
            continue
        if "FORMAT_FAILURE" in (ep.get("tags") or []) or (ep.get("usage") or {}).get("exhausted_reason"):
            continue
        if str(ep.get("final_answer") or "").strip() == "":
            continue
        out[str(ep["question_id"])] = ep
    return out


def episode_calls(dump_dirs, session: str, started_at: str, finished_at: str) -> list[dict]:
    """The usable model calls of one scored attempt, in time order, from every dump dir that holds the session."""
    lo, hi = _ts(started_at) - SLACK_S, _ts(finished_at) + SLACK_S
    calls = []
    for d in dump_dirs:
        p = Path(d) / f"{session}.jsonl"
        if not p.exists():
            continue
        for line in open(p):
            try:
                rec = json.loads(line)
            except Exception:                                     # noqa: BLE001
                continue
            if not (lo <= rec.get("t", 0) <= hi) or rec.get("status") != 200:
                continue
            resp = rec.get("response") or {}
            if resp.get("stop_reason") == "max_tokens" or not resp.get("content"):
                continue
            blocks = resp["content"]
            if not any(b.get("type") == "tool_use" for b in blocks) and \
                    not "".join(b.get("text") or "" for b in blocks if b.get("type") == "text").strip():
                continue                     # thinking followed by nothing: would teach stopping empty-handed
            rec["_dir"] = str(d)             # a re-run session can span several dump dirs
            calls.append(rec)
    return sorted(calls, key=lambda r: r["t"])


def img_root_of(rec: dict) -> Path:
    return Path(rec["_dir"]) / "img"


def missing_images(row: dict) -> list[str]:
    return [p for p in row["images"] if not os.path.exists(p)]


def cap_calls(calls: list[dict], k: int, qid: str) -> list[dict]:
    """At most k calls of an episode, drawn with a per-question seed, in their original order (k <= 0: all)."""
    if k <= 0 or len(calls) <= k:
        return calls
    import random
    keep = sorted(random.Random(zlib.crc32(qid.encode())).sample(range(len(calls)), k))
    return [calls[i] for i in keep]


def in_val_split(qid: str, val_frac: float) -> bool:
    """Whether a question's episode is held out; a hash of the id, so the split is stable across exports."""
    return (zlib.crc32(qid.encode()) % 1000) < val_frac * 1000


def refs_as_urls(obj):
    """sha256 image refs -> url sources ("sha256:<hash>.<ext>"), which vLLM's converter passes through unchanged."""
    if isinstance(obj, list):
        return [refs_as_urls(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    src = obj.get("source")
    if obj.get("type") == "image" and isinstance(src, dict) and src.get("type") == "sha256":
        ext = str(src.get("media_type") or "image/jpeg").split("/")[-1]
        return {**obj, "source": {"type": "url", "url": f"sha256:{src['sha256']}.{ext}"}}
    return {k: refs_as_urls(v) for k, v in obj.items()}


def vllm_converter(request: dict) -> tuple[list[dict], list[dict]]:
    """(OpenAI messages, OpenAI tools) exactly as vLLM 0.18's /v1/messages endpoint builds them."""
    from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
    from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
    req = AnthropicServingMessages._convert_anthropic_to_openai_request(
        AnthropicMessagesRequest.model_validate(refs_as_urls(request)))
    tools = [t.model_dump(exclude_none=True) for t in (req.tools or [])]
    return [m if isinstance(m, dict) else dict(m) for m in req.messages], tools


def _img_path(url: str, img_root) -> str:
    name = url.split(":", 1)[1]                                  # "<sha>.<ext>"
    return str(Path(img_root) / name[:2] / name)


def _flatten(content, img_root, images: list[str]) -> str:
    """Content as vLLM renders it for Qwen templates: image placeholders first, then non-empty texts, joined by "\\n"."""
    if isinstance(content, str) or content is None:
        texts, n_img = [content or ""], 0
    else:
        texts, n_img = [], 0
        for p in content:
            if p.get("type") == "text":
                texts.append(p.get("text") or "")
            elif p.get("type") == "image_url":
                images.append(_img_path(p["image_url"]["url"], img_root))
                n_img += 1
    texts = [t for t in texts if t]
    if any("<image>" in t for t in texts):
        raise ValueError("literal <image> in message text would become a phantom placeholder")
    text = "\n".join(texts)
    return "\n".join(["<image>"] * n_img + ([text] if text else []))


def row_from_call(messages: list[dict], tools: list[dict], response: list[dict], img_root) -> dict:
    """One training row: the converted context, then the reply as the final assistant turn."""
    images: list[str] = []
    out = []
    for m in messages:
        r = {"role": m["role"], "content": _flatten(m.get("content"), img_root, images)}
        if m.get("tool_calls"):
            r["tool_calls"] = [{"id": c.get("id"), "type": "function",
                                "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                               for c in m["tool_calls"]]
        if m["role"] == "tool":
            r["tool_call_id"] = m.get("tool_call_id")
        out.append(r)
    think = "".join(b.get("thinking") or "" for b in response if b.get("type") == "thinking").strip()
    text = "".join(b.get("text") or "" for b in response if b.get("type") == "text").strip()
    calls = [{"id": b.get("id"), "type": "function",
              "function": {"name": b.get("name"), "arguments": json.dumps(b.get("input") or {})}}
             for b in response if b.get("type") == "tool_use"]
    last = {"role": "assistant", "content": f"<think>\n{think}\n</think>\n\n{text}" if think else text}
    if calls:
        last["tool_calls"] = calls
    out.append(last)
    return {"messages": out, "tools": json.dumps(tools), "images": images}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", default="", help="collection run directory (default layout: shard0/r0 and reqdump_*)")
    ap.add_argument("--episodes", default="", help="directory of trajectory records (default: RUN/shard0/r0)")
    ap.add_argument("--dumps", nargs="+", default=None, help="request-dump directories (default: every RUN/reqdump_*)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-num", type=float, default=0.5, help="minimum MRA of a kept numeric episode")
    ap.add_argument("--val-frac", type=float, default=0.03, help="fraction of questions held out in val.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="episodes, for a dry run")
    ap.add_argument("--max-calls", type=int, default=0, help="calls per episode (0 = all)")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if not a.run_dir and not (a.episodes and a.dumps):
        ap.error("give --run-dir, or both --episodes and --dumps")
    run = Path(a.run_dir) if a.run_dir else None
    dumps = list(a.dumps) if a.dumps else sorted(glob.glob(str(run / "reqdump_*")))
    episodes_dir = Path(a.episodes) if a.episodes else run / "shard0" / "r0"
    eps = select_episodes(episodes_dir, a.min_num)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    per_type = collections.Counter()
    n_calls = []
    with open(out / "train.jsonl", "w") as tr, open(out / "val.jsonl", "w") as va:
        for k, (qid, ep) in enumerate(sorted(eps.items())):
            if a.limit and k >= a.limit:
                break
            calls = episode_calls(dumps, (ep.get("usage") or {}).get("session_id") or f"codex-q{qid}",
                                  ep["started_at"], ep["finished_at"])
            if not calls:
                stats["episodes_without_dump"] += 1
                continue
            stats["calls_available"] += len(calls)
            calls = cap_calls(calls, a.max_calls, qid)
            fh = va if in_val_split(qid, a.val_frac) else tr
            for rec in calls:
                msgs, tools = vllm_converter(rec["request"])
                row = row_from_call(msgs, tools, rec["response"]["content"], img_root_of(rec))
                if missing_images(row):
                    stats["rows_missing_image"] += 1
                    continue
                row.update({"qid": qid, "qtype": ep["question_type"], "call": rec["call"],
                            "input_tokens": (rec["response"].get("usage") or {}).get("input_tokens")})
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["rows"] += 1
            stats["episodes"] += 1
            per_type[ep["question_type"]] += 1
            n_calls.append(len(calls))
    man = {"run_dir": str(run) if run else None, "episodes_dir": str(episodes_dir), "dump_dirs": dumps,
           "selected": len(eps), **stats, "per_type": per_type,
           "calls_per_episode_median": st.median(n_calls) if n_calls else 0, "min_num": a.min_num,
           "max_calls": a.max_calls}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man))
    return 0


if __name__ == "__main__":
    sys.exit(main())
