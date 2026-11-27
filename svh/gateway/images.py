"""Counting and capping images in Messages-shaped requests."""
from __future__ import annotations

import os
from typing import Any


def count_anthropic_images(messages: list[dict[str, Any]]) -> int:
    """Images in a Messages-shaped list, including inside tool_result blocks."""
    total = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "image":
                total += 1
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                total += sum(1 for sub in block["content"]
                             if isinstance(sub, dict) and sub.get("type") == "image")
    return total


# vLLM's --limit-mm-per-prompt rejects prompts with more images; turn-based eviction cannot guarantee the bound.
MAX_LOCAL_IMAGES = int(os.environ.get("SVH_MAX_IMAGES_PER_PROMPT", "64"))


def cap_images(messages: list[dict[str, Any]], max_images: int) -> tuple[list[dict[str, Any]], int]:
    """Replace the OLDEST images beyond `max_images` with the eviction placeholder; below the cap, a no-op."""
    excess = count_anthropic_images(messages) - max_images
    if excess <= 0:
        return messages, 0
    gone = 0

    def swap(blocks: list) -> list:
        nonlocal gone
        out = []
        for b in blocks:
            if gone < excess and isinstance(b, dict) and b.get("type") == "image":
                gone += 1
                out.append({"type": "text", "text": "[image evicted from context]"})
            elif isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                out.append({**b, "content": swap(b["content"])})
            else:
                out.append(b)
        return out

    msgs = [{**m, "content": swap(m["content"])} if isinstance(m.get("content"), list) else m for m in messages]
    return msgs, gone
