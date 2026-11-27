"""Reasoning-time perception audit: perceptual claims extracted from each turn's reasoning are checked with the
identity checker before the turn's tool calls run.
"""
from __future__ import annotations

import json
import re
import urllib.request

EXTRACT_SYSTEM = """You read one step of an agent's reasoning about an indoor video and list the PERCEPTUAL
claims in it: statements about what is in the video that the agent asserts as fact or is about to act
on (for example by clicking a pixel). Ignore questions, options it merely considers and rejects, tool
names, and numbers read from tool results (distances, areas, coordinates in metres).

Reply with ONE JSON object and nothing else:
{"claims": [ {"type": T, "object": "...", "other": "...", "time": seconds or null, "tile": "rN.tS" or null,
  "uv": [u, v] or null, "count": integer or null, "relation": "...", "span": "exact words"} ]}

T is one of:
- "object_at_time": an object is visible in a given frame/time/tile, optionally at a pixel (u,v in 0..1)
- "count": how many of an object there are (in one frame if a time is given, else in the whole video)
- "temporal": order or time of appearance ("X appears before Y", "X first appears at 12 s")
- "spatial": where an object is relative to another or to the room ("X is left of Y", "X is near the window")
Use null for fields that do not apply. If there are no perceptual claims, reply {"claims": []}."""

KINDS = ("object_at_time", "count", "temporal", "spatial")


def parse_claims(raw: str) -> list[dict]:
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return []
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    cl = d.get("claims") if isinstance(d, dict) else None
    return [c for c in cl if isinstance(c, dict) and c.get("type") in KINDS] if isinstance(cl, list) else []


def claim_time(c: dict) -> float | None:
    v = c.get("time")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    tile = c.get("tile")
    if isinstance(tile, str):
        m = re.search(r"\.t(\d+(?:\.\d+)?)", tile)
        if m:
            return float(m.group(1))
    return None


def claim_uv(c: dict) -> tuple[float, float] | None:
    uv = c.get("uv")
    if not (isinstance(uv, list) and len(uv) == 2 and all(isinstance(x, (int, float)) for x in uv)):
        return None
    u, v = float(uv[0]), float(uv[1])
    if u > 1 or v > 1:                       # the 0..1000 grid some replies use
        u, v = u / 1000, v / 1000
    return (u, v) if 0 <= u <= 1 and 0 <= v <= 1 else None


def same_object(a: str, b: str) -> bool:
    """Loose name match between a claim and a click target ("grey sofa" ~ "sofa")."""
    ta = set(re.findall(r"[a-z]+", (a or "").lower()))
    tb = set(re.findall(r"[a-z]+", (b or "").lower()))
    if not ta or not tb:
        return False
    return ta <= tb or tb <= ta or len(ta & tb) / len(ta | tb) >= 0.5


class Perceiver:
    """Claim extractor, called through the gateway on the audit's own session."""

    def __init__(self, gateway: str, model: str, session: str, timeout: float = 120.0):
        self.url = f"{gateway.rstrip('/')}/s/{session}/v1/chat/completions"
        self.model, self.timeout = model, timeout

    def extract(self, text: str) -> list[dict]:
        body = {"model": self.model, "temperature": 0, "max_tokens": 800,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": EXTRACT_SYSTEM},
                             {"role": "user", "content": f"REASONING STEP:\n{text[-6000:]}"}]}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except Exception:                                            # noqa: BLE001
            return []
        return parse_claims(raw)
