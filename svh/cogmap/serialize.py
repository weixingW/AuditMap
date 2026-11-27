"""Render a cognitive map as compact plain text.

Used where images are unavailable or too costly (e.g. the text-only forced-answer turn); unlike the PNG legend, it
also carries the objects' notes.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

MAX_OBJECTS = 60
MAX_ANCHORS = 48           # SVH_MAP_FORCE keeps up to 48 frames on the map
MAX_RESULTS = 30
MAX_NOTE = 240
MAX_PAIRS = 40


def _fmt_xyz(w) -> str:
    if not w or len(w) < 3:
        return "unmeasured"
    return f"({w[0]:.2f}, {w[1]:.2f}, {w[2]:.2f})"


def _first_json(text: str) -> dict | None:
    i = text.find("{")
    if i < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[i:])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _r(x, nd=2):
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return x


def summarize_result(tool: str, text: str, args: dict | None = None) -> str:
    """One line of what a tool result found, for the map's TOOL RESULTS (SVH_MAP_EDIT)."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    audit = re.search(r"\[audit\] (c\d+) \(identity: ([^)]*)\) (VERIFIED after correction|VERIFIED|REJECTED|FIXED)"
                      r"[^\[]*?(?:is at|at) \[([-\d., ]+)\]", text)
    if tool == "point_to_3d" and audit:
        verdict = {"VERIFIED after correction": "corrected"}.get(audit.group(3), audit.group(3).lower())
        w = [float(x) for x in audit.group(4).split(",")][:3]
        t = re.search(r"seen at t=([\d.]+)s", text)
        return f"{audit.group(2)}: {verdict} by the audit {audit.group(1)} at {_fmt_xyz(w)}" + (
            f", seen at t={t.group(1)}s" if t else "")
    if tool == "point_to_3d" and "REJECTED" in text:
        m = re.search(r"\[audit\] (c\d+) \(identity: ([^)]*)\) REJECTED: (.{0,160}?)(?:, so no 3D point|\. [A-Z]|$)",
                      text)
        if m:
            return f"{m.group(2)}: REJECTED by the audit {m.group(1)} ({m.group(3)[:140]})"
    if text.startswith("REFUSED"):
        return "refused: " + text[len("REFUSED:"):].strip()[:140]
    d = _first_json(text)
    if d is None:
        return text[:160]
    if tool == "point_to_3d":
        who = next((str(args[k]) for k in ("target", "object", "name") if args and args.get(k)), "")
        return ((f"{who}: " if who else "") + f"point {_fmt_xyz(d.get('world'))}, depth usable={d.get('usable')}, "
                f"confidence={_r(d.get('confidence'))}, t={_r(d.get('timestamp_used'))}s")
    if tool == "birdseye_map":
        ext = d.get("extent_m") or []
        marks = ", ".join(f"{m.get('label')}={_fmt_xyz(m.get('world'))}" for m in (d.get("marks") or [])
                          if isinstance(m, dict))
        return (f"floor plan: area {_r(d.get('area_m2'))} m2, extent {' x '.join(str(_r(x)) for x in ext)} m, "
                f"occupied {_r(d.get('occupied_area_m2'))} m2" + (f"; marks {marks}" if marks else ""))
    if tool == "elevation_slice":
        band = d.get("height_band_m") or []
        ext = d.get("extent_m") or []
        return (f"slab {'-'.join(str(_r(x)) for x in band)} m: occupied {_r(d.get('occupied_area_m2'))} m2, area "
                f"{_r(d.get('area_m2'))} m2, extent {' x '.join(str(_r(x)) for x in ext)} m")
    if tool == "standpoint_view":
        parts = [f"#{x.get('index')} {_fmt_xyz(x.get('world'))}: {x.get('side')} {_r(x.get('bearing_deg'), 0)} deg, "
                 f"{_r(x.get('distance_m'))} m" for x in (d.get("targets") or []) if isinstance(x, dict)]
        return f"standpoint at {_fmt_xyz(d.get('stand_at'))}: " + ("; ".join(parts) if parts else "no targets")
    if tool == "depth_overlay":
        return (f"depth at t={_r(d.get('timestamp_used'))}s: range {d.get('depth_range_m')} m, confident "
                f"{_r(d.get('confident_fraction'))}, scale plausible={d.get('scale_plausible')}")
    keep = {k: v for k, v in d.items() if not isinstance(v, (list, dict)) or len(json.dumps(v)) <= 60}
    return json.dumps(keep, default=str)[:200]


def map_as_text(path: str | Path, max_chars: int = 9000, pairwise: bool = True, results: bool = True) -> str:
    """Serialise `map.json` as text. Never raises; returns "" if the map is missing or unreadable."""
    try:
        d = json.loads(Path(path).read_text())
    except Exception:                                                   # noqa: BLE001
        return ""

    objs = [o for o in (d.get("objects") or []) if isinstance(o, dict)]
    anchors = [a for a in (d.get("anchors") or []) if isinstance(a, dict)]
    anchors.sort(key=lambda a: float(a.get("t") or 0.0))

    out: list[str] = ["YOUR COGNITIVE MAP FOR THIS QUESTION (text form).",
                      "This is your recorded evidence. Check measurement quality before using "
                      "coordinates, and cite the ids below.",
                      ""]

    # SVH_OVERVIEW: the opening video description comes first; later entries refine it.
    if d.get("video_description"):
        out.append("VIDEO OVERVIEW (your description of the whole video at the start):")
        out.append("  " + str(d["video_description"]).replace("\n", "\n  ")[:3000])
        out.append("")

    if objs:
        out.append(f"OBJECT REGISTRY ({len(objs)} entries):")
        for o in objs[:MAX_OBJECTS]:
            note = str(o.get("note") or "").replace("\n", " ").strip()[:MAX_NOTE]
            name = str(o.get("name") or "")
            line = f"  {o.get('id')}: {name} at {_fmt_xyz(o.get('world'))}"
            if o.get("room"):
                line += f" in room {o['room']}"
            quality = o.get("measurement")
            if o.get("verified"):
                line += f" [VERIFIED: {str(o['verified'])[:80]}]"
            elif isinstance(quality, dict):
                line += (f" [depth usable={quality.get('usable')}, "
                         f"confidence={quality.get('confidence')}]")
            elif o.get("world"):
                line += " [quality unknown]"
            if o.get("anchors"):
                line += f" [anchors: {', '.join(str(x) for x in o['anchors'][:6])}]"
            out.append(line)
            if note:
                out.append(f"      note: {note}")
        if len(objs) > MAX_OBJECTS:
            out.append(f"  ... {len(objs) - MAX_OBJECTS} more entries omitted")
        out.append("")

        # Precomputed so the agent does not restate distances from earlier prose.
        measured = [o for o in objs if o.get("world") and len(o["world"]) >= 3
                    and not (isinstance(o.get("measurement"), dict)
                             and o["measurement"].get("usable") is False)][:12]
        if pairwise and len(measured) >= 2:
            pairs = []
            for i in range(len(measured)):
                for j in range(i + 1, len(measured)):
                    a, b = measured[i], measured[j]
                    dist = math.dist(a["world"][:3], b["world"][:3])
                    pairs.append((dist, a["id"], b["id"]))
            pairs.sort()
            out.append(f"PAIRWISE DISTANCES between measured objects "
                       f"({min(len(pairs), MAX_PAIRS)} of {len(pairs)}, nearest first):")
            out.append("  These are distances between recorded points, not nearest object "
                       "surfaces; entries with unknown quality remain uncertain.")
            for dist, ai, bi in pairs[:MAX_PAIRS]:
                out.append(f"  {ai} <-> {bi}: {dist:.2f} m")
            out.append("")

    if anchors:
        out.append(f"TIMELINE ({len(anchors)} anchors):")
        for a in anchors[:MAX_ANCHORS]:
            ev = a.get("event") or {}
            label = str(ev.get("name") or a.get("label") or "").replace("\n", " ").strip()
            desc = str(ev.get("description") or "").replace("\n", " ").strip()[:MAX_NOTE]
            notes = str(ev.get("notes") or "").replace("\n", " ").strip()[:MAX_NOTE]
            out.append(f"  {a.get('id')} @ t={float(a.get('t') or 0):.1f}s"
                       + (f" -- {label}" if label else ""))
            for extra in (desc, notes):
                if extra:
                    out.append(f"      {extra}")
            if ev.get("objects"):
                out.append(f"      objects on this frame: {', '.join(str(x) for x in ev['objects'][:8])}")
        if len(anchors) > MAX_ANCHORS:
            out.append(f"  ... {len(anchors) - MAX_ANCHORS} more anchors omitted")
        out.append("")

    # SVH_MAP_FORCE: kept tool results, newest last, with the audit's current verdict.
    res = [r for r in (d.get("results") or []) if isinstance(r, dict)] if results else []
    if res:
        out.append(f"TOOL RESULTS kept on the map ({min(len(res), MAX_RESULTS)} newest of {len(res)}; "
                   f"audit = the audit's current verdict on that result):")
        for r in res[-MAX_RESULTS:]:
            t = r.get("t")
            head = f"  {r.get('rid') or '-'} {r.get('tool')}" + (f" @ t={float(t):.1f}s" if t is not None else "")
            tag = r.get("audit") if r.get("audit") not in (None, "none") else ""
            if tag:
                head += f" [audit: {tag}{' ' + r['claim'] if r.get('claim') else ''}]"
            if r.get("corrected_world"):
                head += f" corrected to {_fmt_xyz(r['corrected_world'])}"
            out.append(head)
            out.append(f"      {str(r.get('summary') or r.get('result') or '')[:200]}")
        out.append("")

    revs = [r for r in (d.get("revisions") or []) if isinstance(r, dict)]
    if revs:
        out.append(f"REVISIONS recorded ({len(revs)}); changes do not certify correctness:")
        for r in revs[-12:]:
            out.append(f"  {r.get('target')}.{r.get('field_') or r.get('field')}: "
                       f"{str(r.get('before'))[:60]} -> {str(r.get('after'))[:60]}")
        out.append("")

    if d.get("notes"):
        out.append(f"MAP NOTES: {str(d['notes'])[:600]}")

    text = "\n".join(out)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[map text truncated]"
    return text
