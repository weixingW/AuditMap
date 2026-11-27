"""Extract values from the agent's reasoning: numbers with a unit, direction labels and timestamps.

Bare numbers (coordinates, confidences) are not claims and are ignored.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .checks import normalise_label, to_metres

_UNIT_ALIASES = {"meter": "m", "meters": "m", "metre": "m", "metres": "m", "m²": "m2",
                 "m^2": "m2", "sq m": "m2", "sq. m": "m2", "sqm": "m2",
                 "square meters": "m2", "square metres": "m2", "centimeters": "cm",
                 "centimetres": "cm", "centimeter": "cm", "centimetre": "cm"}
# A number with a unit, not inside a bracketed list like [1.2, 0.4, 0.3].
_NUM = re.compile(
    r"(?<![\w.\[,\-])(-?\d+(?:\.\d+)?)\s*"
    r"(square met(?:er|re)s|sq\.? ?m|m²|m\^2|m2|centimet(?:er|re)s?|cm|mm|met(?:er|re)s?|m)\b"
    r"(?!\s*/)")
_TIME = re.compile(r"(?:\bt\s*=\s*|\bat\s+)(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)\b", re.I)
_DIR = re.compile(r"\b(front-left|front-right|back-left|back-right|front|back|behind|left|right)\b",
                  re.I)
# A direction cited with a `.side` source, e.g. "front-left (r8.targets[0].side)"; "lower-left (r15)" is not one.
_DIR_CITED = re.compile(r"\b(front-left|front-right|back-left|back-right|front|back|behind|left|right)\b"
                        r"(?=\s*[(\[]\s*r\d+(?:\.[A-Za-z_][\w]*(?:\[\d+\])*)*\.side\b)", re.I)


def extract(text: str, directions: bool | str = True) -> list[dict]:
    """Mentions with `start`/`end` offsets. Free-text direction words are skipped with directions=False."""
    text = text or ""
    out: list[dict] = []
    t_spans = []
    for m in _TIME.finditer(text):
        t_spans.append(m.span())
        out.append({"type": "temporal", "value": float(m.group(1)), "unit": "s",
                    "text": m.group(0), "start": m.start(1), "end": m.end()})
    for m in _NUM.finditer(text):
        if any(a <= m.start() < b for a, b in t_spans):
            continue
        unit = _UNIT_ALIASES.get(m.group(2).lower(), m.group(2).lower())
        out.append({"type": "number", "value": float(m.group(1)), "unit": unit,
                    "text": m.group(0), "start": m.start(1), "end": m.end()})
    if directions:
        for m in (_DIR_CITED if directions == "cited" else _DIR).finditer(text):
            out.append({"type": "direction", "value": normalise_label(m.group(1)), "unit": "",
                        "text": m.group(0), "start": m.start(), "end": m.end()})
    return out


def read_last_turn(reasoning_dir: str | None, session: str) -> tuple[str, dict | None]:
    """The agent's latest model turn from the gateway's reasoning log: (reasoning + text, ref)."""
    if not reasoning_dir:
        return "", None
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in session)[:120]
    p = Path(reasoning_dir) / f"{safe}.jsonl"
    if not p.exists():
        return "", None
    lines = [l for l in p.read_text(errors="replace").splitlines() if l.strip()]
    if not lines:
        return "", None
    try:
        rec = json.loads(lines[-1])
    except json.JSONDecodeError:
        return "", None
    text = (rec.get("reasoning") or "") + "\n" + (rec.get("text") or "")
    return text, {"session": session, "line": len(lines),
                  "sha256": hashlib.sha256(lines[-1].encode()).hexdigest()}


def read_turns(reasoning_dir: str | None, session: str, after_line: int) -> list[tuple[str, dict]]:
    """Every model turn after `after_line`, oldest first, so turns with only exempt tool calls are not skipped."""
    if not reasoning_dir:
        return []
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in session)[:120]
    p = Path(reasoning_dir) / f"{safe}.jsonl"
    if not p.exists():
        return []
    lines = [l for l in p.read_text(errors="replace").splitlines() if l.strip()]
    out = []
    for i in range(after_line, len(lines)):
        try:
            rec = json.loads(lines[i])
        except json.JSONDecodeError:
            continue
        out.append(((rec.get("reasoning") or "") + "\n" + (rec.get("text") or ""),
                    {"session": session, "line": i + 1,
                     "sha256": hashlib.sha256(lines[i].encode()).hexdigest()}))
    return out


def matches_value(m: dict, value, unit: str) -> bool:
    if m["type"] == "direction":
        return isinstance(value, str) and normalise_label(value) == m["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    from .checks import copy_ok
    return copy_ok(m["value"], m["unit"], value, unit)[0]


# Units of the numeric fields the tools return.
FIELD_UNIT = {"distance_m": "m", "forward_m": "m", "lateral_m": "m", "margin_m": "m",
              "height_above_floor_m": "m", "area_m2": "m2", "occupied_area_m2": "m2",
              "rect_area_m2": "m2", "camera_height_m": "m", "ceiling_height_m": "m",
              "timestamp_used": "s", "t": "s", "duration_seconds": "s",
              "bearing_deg": "deg", "grid_spacing_m": "m"}


def _walk(x, path):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _walk(v, f"{path}.{k}" if path else k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, x


def find_in_fields(m: dict, fields: dict, rid: str) -> str | None:
    """First source ref inside one result's fields whose value matches mention `m`."""
    for path, v in _walk(fields, ""):
        leaf = path.split(".")[-1].split("[")[0]
        if m["type"] == "direction" and leaf == "side" and matches_value(m, v, ""):
            return f"{rid}.{path}"
        if m["type"] in ("number", "temporal") and leaf in FIELD_UNIT and \
                matches_value(m, v, FIELD_UNIT[leaf]):
            return f"{rid}.{path}"
    return None
