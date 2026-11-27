"""Reduce a click target to the whole object the identity checker should find.

Parts ("left end of the sofa") and relations ("power strip on bed") are dropped, since the checker cannot box a
part; instance-picking directions ("left chair") are kept.
"""
from __future__ import annotations

import re

PART = {"corner", "corners", "edge", "edges", "end", "ends", "side", "sides", "top", "bottom", "leg", "legs",
        "surface", "tip", "base", "rim", "arm", "armrest", "seat", "foot", "head", "center", "centre",
        "middle", "face", "panel", "lid", "front", "back", "tank"}
DIR = {"left", "right", "front", "back", "top", "bottom", "upper", "lower", "near", "far", "north",
       "south", "east", "west", "inner", "outer", "middle", "center", "centre", "rear"}
RELATIONS = ("in front of", "left of", "right of", "next to", "on top of", "beside", "behind", "under",
             "above", "below", "near", "against", "on", "by")


def _tokens(s: str) -> list[str]:
    return [t for t in re.split(r"[\s\-]+", s) if t]


# Corner/side abbreviations agents put in map ids ("tv_br", "table_tl").
ABBREV = {"tl", "tr", "bl", "br", "lt", "rt", "l", "r", "c"}


def _from_id(raw: str) -> str:
    """Map id as words: "dining_table" -> "dining table", "chair2" -> "chair", "tv_br" -> "tv"."""
    if not re.search(r"[_\d]", raw):
        return raw
    s = re.sub(r"(?<=[A-Za-z])\d+\b", "", raw.replace("_", " "))
    toks = [t for t in s.split() if not t.isdigit() and t.lower() not in ABBREV]
    return " ".join(toks) or raw


def checked_name(name: str) -> str:
    raw = _from_id(str(name or "").strip())
    s = re.sub(r"^(the|a|an)\s+", "", raw.lower()).strip()
    if not s:
        return raw
    # "X's left arm" -> X
    m = re.match(r"^(.+?)'s\s+(.+)$", s)
    if m and any(t in PART for t in _tokens(m.group(2))):
        return m.group(1).strip()
    # "X <relation> Y" -> X   (longest relations first, whole words only)
    for rel in RELATIONS:
        m = re.match(rf"^(.+?)\s+{re.escape(rel)}\s+(the\s+)?\S.*$", s)
        if m and not (rel in ("on", "by") and m.group(1) in PART):
            head = m.group(1).strip()
            if rel == "on top of" or not set(_tokens(head)) <= (PART | DIR):
                return checked_name(head) if head != s else head
    # "<part words> of (the) X" -> X
    m = re.match(r"^(.+?)\s+of\s+(the\s+)?(.+)$", s)
    if m and set(_tokens(m.group(1))) <= (PART | DIR) and any(t in PART for t in _tokens(m.group(1))):
        return m.group(3).strip()
    # "X <trailing part/direction words>" where a part noun is among them -> X
    toks = _tokens(s)
    i = len(toks)
    while i > 1 and toks[i - 1] in (PART | DIR | {"of"}):
        i -= 1
    tail = toks[i:]
    if tail and any(t in PART for t in tail):
        return " ".join(toks[:i])
    # "X <part> of <Y>": "toilet back of tank" -> the object named first
    m = re.match(r"^(.+?)\s+(\S+)\s+of\s+(.+)$", s)
    if m and m.group(2) in PART and not set(_tokens(m.group(1))) <= (PART | DIR):
        return m.group(1).strip()
    return raw
