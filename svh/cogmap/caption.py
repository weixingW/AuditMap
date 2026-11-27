"""One-line checker captions for frames filed on the cognitive map (SVH_MAP_EDIT with SVH_MAP_CAPTION != 0).

The checker runs on its own gateway session, so captions do not cost the agent's budget.
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.request

SYSTEM = ("You write one line in a notebook about one frame of a video. Plain text only, at most 30 words, no "
          "preamble.")


def _budget() -> int:
    v = os.environ.get("SVH_MAP_CAPTION_MAX_TOKENS", "").strip() or os.environ.get("SVH_AUDIT_CHECKER_MAX_TOKENS", "")
    return int(v) if str(v).strip().isdigit() and int(v) > 0 else 96


def clean(text: str) -> str:
    """One line, thinking removed, at most 40 words."""
    t = re.sub(r"<think>.*?</think>", " ", str(text or ""), flags=re.S)
    t = re.sub(r"\s+", " ", t).strip().strip('"')
    words = t.split(" ")
    return " ".join(words[:40]) if t else ""


class Captioner:
    """OpenAI-compatible chat call via the gateway's checker session or a direct `url`."""

    def __init__(self, gateway: str, model: str, session: str, question: str = "", timeout: float = 60.0,
                 url: str | None = None):
        self.url = url or f"{gateway.rstrip('/')}/s/{session}/v1/chat/completions"
        self.model, self.timeout, self.question = model, timeout, question

    def request_body(self, frame_jpeg: bytes) -> dict:
        ask = ("List what this frame shows: first the objects the question below is about -- how many distinct "
               "instances of each are visible and where in the frame -- or say they are not visible; then the other "
               "main objects or the part of the room.")
        if self.question:
            ask += f"\nQuestion: {self.question}"
        return {"model": self.model, "temperature": 0, "max_tokens": _budget(),
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": [
                                 {"type": "text", "text": ask},
                                 {"type": "image_url", "image_url": {
                                     "url": "data:image/jpeg;base64," + base64.b64encode(frame_jpeg).decode()}}]}]}

    def caption(self, frame_jpeg: bytes) -> str:
        req = urllib.request.Request(self.url, data=json.dumps(self.request_body(frame_jpeg)).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except Exception:                                                # noqa: BLE001
            return ""
        return clean(raw)
