"""Render a CogMap to a single stitched PNG for the agent and an HTML page for humans.

The HTML adds what rasterising loses: full descriptions, the revision log and full-resolution artifacts.
"""

from __future__ import annotations

import html
import io
from pathlib import Path

from PIL import Image, ImageDraw

from .schema import SLOTS, Anchor, CogMap

THUMB = (190, 150)       # smallest size at which depth legends stay readable
PAD, GAP = 14, 8
HEADER = 30
AXIS_H = 26
EVENT_LINES = 9          # event text lines rendered into the PNG before truncating
LINE_H = 13

# Anthropic's Messages API rejects images with a side over 2000 px in many-image requests, so the layout solves for a
# size that fits instead of growing with the anchor count.
MAX_SIDE = 1980
MIN_THUMB_W = 110        # below this the depth legend is unreadable

BG = (250, 250, 248)
INK = (24, 24, 26)
MUTED = (108, 112, 118)
RULE = (176, 180, 186)
AXIS = (40, 42, 46)
EMPTY = (238, 238, 236)


def _load(path: str | Path, size: tuple[int, int]) -> Image.Image | None:
    try:
        return Image.open(path).convert("RGB").resize(size, Image.LANCZOS)
    except Exception:
        return None


def _wrap(text: str, width: int) -> list[str]:
    out: list[str] = []
    for para in (text or "").splitlines() or [""]:
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if len(trial) > width:
                out.append(line)
                line = word
            else:
                line = trial
        out.append(line)
    return [ln for ln in out if ln != ""] or [""]


def _event_lines(a: Anchor, objects: dict[str, str], chars: int = 30) -> list[str]:
    ev = a.event
    lines: list[str] = []
    if ev.name:
        lines += _wrap(f"{ev.name}", chars)
    if ev.objects:
        named = ", ".join(objects.get(o, o) for o in ev.objects)
        lines += _wrap(f"obj: {named}", chars)
    if ev.description:
        lines += _wrap(ev.description, chars)
    if ev.notes:
        lines += _wrap(f"note: {ev.notes}", chars)
    return lines


def _used_slots(anchors: list[Anchor]) -> list[str]:
    """The fixed slots at least one anchor has filled; rows nobody uses are dropped."""
    used = [s for s in SLOTS if any(s in a.visual for a in anchors)]
    return used or [SLOTS[-1]]        # always show at least the key-frame row


def audit_summary(m: CogMap) -> str:
    """One-line summary of the audit verdicts, values and identity checks counted apart."""
    vals = [c for c in m.audit_claims if c.get("type") != "identity"]
    ids = [c for c in m.audit_claims if c.get("type") == "identity"]
    n = lambda cs, st: sum(c.get("status") == st for c in cs)
    parts = [f"{n(vals, 'cleared')} verified", f"{n(vals, 'consistent')} consistent",
             f"{n(vals, 'fixed')} fixed", f"{n(vals, 'open')} unverified"]
    if ids:
        parts.append(f"identity {n(ids, 'cleared')}/{len(ids)} verified")
    return "AUDIT: " + " · ".join(parts)


def _header_h(m: CogMap) -> int:
    """Header height, with a line each for the video description and the audit summary."""
    return HEADER + 14 * bool(m.video_description) + 14 * bool(m.audit_claims)


def _layout(n: int, has_extra: bool, n_slots: int = 3, header: int = HEADER
            ) -> tuple[tuple[int, int], int, int, int, int]:
    """(thumb, cols, rows, width, height) fitting MAX_SIDE: anchors wrap into bands first, then thumbnails shrink."""
    if n <= 0:
        return THUMB, 1, 1, 400, 200

    for num in range(20, 4, -1):                     # thumbnail scale, twentieths
        # Clamp both dimensions together to keep the aspect ratio.
        tw = int(THUMB[0] * num / 20)
        th = int(THUMB[1] * num / 20)
        if tw < MIN_THUMB_W:
            tw, th = MIN_THUMB_W, int(THUMB[1] * MIN_THUMB_W / THUMB[0])
        col_w = tw + PAD
        cols = max(1, (MAX_SIDE - PAD - 58) // col_w)
        rows = -(-n // cols)                          # ceil
        band = ((th + GAP) if has_extra else 0) + n_slots * (th + GAP) + AXIS_H \
            + EVENT_LINES * LINE_H + 10 + 18
        w = PAD + min(n, cols) * col_w + 58
        h = header + rows * band + 24
        if w <= MAX_SIDE and h <= MAX_SIDE:
            return (tw, th), cols, rows, w, h

    # Minimum size reached; the header tells the agent to zoom.
    tw, th = MIN_THUMB_W, int(THUMB[1] * MIN_THUMB_W / THUMB[0])
    col_w = tw + PAD
    cols = max(1, (MAX_SIDE - PAD - 58) // col_w)
    rows = -(-n // cols)
    band = ((th + GAP) if has_extra else 0) + n_slots * (th + GAP) + AXIS_H \
        + EVENT_LINES * LINE_H + 10 + 18
    return (tw, th), cols, rows, PAD + min(n, cols) * col_w + 58, header + rows * band + 24


def to_png(m: CogMap, out_path: str | Path) -> tuple[Path, tuple[int, int]]:
    anchors = m.ordered()
    n = len(anchors)
    has_extra = any(a.extra for a in anchors)
    slots = _used_slots(anchors)
    header = _header_h(m)
    thumb, cols, rows, W, H = _layout(n, has_extra, len(slots), header)
    tw, th = thumb
    col_w = tw + PAD
    extra_h = (th + GAP) if has_extra else 0
    event_h = EVENT_LINES * LINE_H + 10
    band = extra_h + len(slots) * (th + GAP) + AXIS_H + event_h + 18
    shrunk = tw < THUMB[0]

    cv = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(cv)
    head = (f"COGNITIVE MAP  ·  {m.video_key}  ·  q{m.question_id}  ·  {n} anchors  ·  "
            f"{len(m.objects)} objects  ·  {m.duration:.0f}s")
    if rows > 1:
        head += f"  ·  {rows} bands, read left to right then top to bottom"
    missing = [s for s in SLOTS if s not in slots]
    if missing:
        head += f"  ·  no anchor has {'/'.join(missing)} attached"
    if tw <= MIN_THUMB_W:
        head += "  ·  THUMBNAILS AT MINIMUM SIZE: zoom an anchor to read its legends"
    dr.text((PAD, 8), head, fill=INK)
    y_head = 22
    if m.video_description:
        dr.text((PAD, y_head), ("VIDEO: " + m.video_description)[:220], fill=INK)
        y_head += 14
    if m.audit_claims:
        dr.text((PAD, y_head), audit_summary(m) + "  (verdicts listed in the map's HTML and map_view)",
                fill=INK)

    obj_names = {o.id: o.name for o in m.objects}
    chars = max(14, int(30 * tw / THUMB[0]))          # event text wraps to the column width

    for i, a in enumerate(anchors):
        r, c = divmod(i, cols)
        x = PAD + c * col_w
        top = header + r * band
        y_extra = top
        y_vis = top + extra_h
        y_axis = y_vis + len(slots) * (th + GAP) + 4
        y_evt = y_axis + AXIS_H

        if c == 0:                                     # one axis per band
            dr.line([(PAD, y_axis + 8), (W - 6, y_axis + 8)], fill=AXIS, width=2)
            dr.polygon([(W - 6, y_axis + 8), (W - 14, y_axis + 4), (W - 14, y_axis + 12)],
                       fill=AXIS)
            dr.text((W - 52, top - 20 if r == 0 else top + 2), "Visual", fill=MUTED)
            dr.text((W - 52, y_evt + 2), "Text", fill=MUTED)

        if has_extra and a.extra:
            im = _load(a.extra[0].path, thumb)
            if im is not None:
                cv.paste(im, (x, y_extra))
                dr.rectangle([x, y_extra, x + tw, y_extra + th], outline=RULE)
                dr.text((x + 3, y_extra + th - 12),
                        (a.extra[0].caption or a.extra[0].slot)[:28], fill=(250, 250, 250))
                if len(a.extra) > 1:
                    dr.text((x + tw - 26, y_extra + 3), f"+{len(a.extra) - 1}", fill=INK)

        for k, slot in enumerate(slots):
            y = y_vis + k * (th + GAP)
            art = a.visual.get(slot)
            im = _load(art.path, thumb) if art else None
            if im is None:
                dr.rectangle([x, y, x + tw, y + th], fill=EMPTY, outline=RULE)
                if not shrunk:
                    dr.text((x + 6, y + th // 2 - 6), f"{slot}: not attached", fill=MUTED)
            else:
                cv.paste(im, (x, y))
                dr.rectangle([x, y, x + tw, y + th], outline=RULE)
                dr.text((x + 3, y + 2), slot, fill=(250, 250, 250))

        dr.line([(x + tw // 2, y_axis + 2), (x + tw // 2, y_axis + 14)], fill=AXIS, width=2)
        dr.text((x, y_axis + 15), f"{a.id}  {a.t:.1f}s", fill=INK)

        bx0, by0, bx1, by1 = x, y_evt, x + tw, y_evt + event_h - 8
        for sx in range(bx0, bx1, 6):
            dr.line([(sx, by0), (min(sx + 3, bx1), by0)], fill=RULE)
            dr.line([(sx, by1), (min(sx + 3, bx1), by1)], fill=RULE)
        for sy in range(by0, by1, 6):
            dr.line([(bx0, sy), (bx0, min(sy + 3, by1))], fill=RULE)
            dr.line([(bx1, sy), (bx1, min(sy + 3, by1))], fill=RULE)
        lines = _event_lines(a, obj_names, chars)
        # Reserve the last line for the truncation note and stay inside the box.
        room = EVENT_LINES - (1 if len(lines) > EVENT_LINES else 0)
        for k, ln in enumerate(lines[:room]):
            y = by0 + 4 + k * LINE_H
            if y + LINE_H > by1 - 2:
                break
            dr.text((bx0 + 5, y), ln[:chars], fill=INK)
        if len(lines) > room:
            dr.text((bx0 + 5, by1 - LINE_H - 2), f"+{len(lines) - room} more (HTML)",
                    fill=MUTED)

    if not anchors:
        dr.text((PAD, header + 20), "empty - no anchors yet", fill=MUTED)

    if m.objects:
        txt = "objects: " + " | ".join(
            f"{o.id}={o.name}" + (f" @({o.world[0]:.1f},{o.world[1]:.1f},{o.world[2]:.1f})"
                                  if o.world else "") + (f" [{o.room}]" if o.room else "")
            + (" [VERIFIED]" if o.verified
               else " [depth unusable]" if o.measurement and not o.measurement["usable"]
               else " [quality unknown]" if o.world and o.measurement is None else "")
            for o in m.objects[:8])
        if len(m.objects) > 8:
            txt += f" | +{len(m.objects) - 8} more"
        dr.text((PAD, H - 20), txt[:400], fill=MUTED)

    # Last resort: downscale the canvas, since an oversized image would be rejected outright.
    if cv.size[0] > MAX_SIDE or cv.size[1] > MAX_SIDE:
        k = min(MAX_SIDE / cv.size[0], MAX_SIDE / cv.size[1])
        cv = cv.resize((max(1, int(cv.size[0] * k)), max(1, int(cv.size[1] * k))),
                       Image.LANCZOS)

    assert cv.size[0] <= 2000 and cv.size[1] <= 2000, \
        f"map render {cv.size} exceeds the 2000 px image limit"

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv.save(out)
    return out, cv.size


def to_html(m: CogMap, out_path: str | Path) -> Path:
    """The human view; image paths are relative to the HTML file."""
    e = html.escape
    out = Path(out_path)

    def src(path: str) -> str:
        try:
            return str(Path(path).resolve().relative_to(out.parent.resolve()))
        except ValueError:                             # outside the map directory
            return Path(path).resolve().as_uri()
    anchors = m.ordered()
    obj_names = {o.id: o.name for o in m.objects}
    rows = []
    for a in anchors:
        vis = "".join(
            (f'<figure><a href="{e(src(a.visual[s].path))}">'
             f'<img src="{e(src(a.visual[s].path))}" alt="{e(s)}"></a>'
             f'<figcaption>{e(s)}'
             f'{(" · " + e(a.visual[s].source)) if a.visual[s].source else ""}'
             f'</figcaption></figure>' if s in a.visual
             else f'<figure class="miss"><div>{e(s)}</div></figure>')
            for s in SLOTS)
        extra = "".join(
            f'<figure><a href="{e(src(x.path))}">'
            f'<img src="{e(src(x.path))}" alt="{e(x.slot)}"></a>'
            f'<figcaption>{e(x.caption or x.slot)}'
            f'{(" · " + e(x.source)) if x.source else ""}</figcaption></figure>'
            for x in a.extra)
        objs = ", ".join(f"{e(obj_names.get(o, o))} <code>{e(o)}</code>" for o in a.event.objects)
        rows.append(f"""
      <div class="col">
        <div class="vis">{extra}{vis}</div>
        <div class="tick"><b>{e(a.id)}</b> · {a.t:.1f}s{(' · ' + e(a.label)) if a.label else ''}</div>
        <div class="evt">
          <div class="nm">{e(a.event.name) or '&mdash;'}</div>
          {f'<div class="ob">{objs}</div>' if objs else ''}
          <p>{e(a.event.description)}</p>
          {f'<p class="nt">{e(a.event.notes)}</p>' if a.event.notes else ''}
        </div>
      </div>""")

    revs = "".join(
        f"<tr><td>{r.step}</td><td><code>{e(r.target)}</code></td><td>{e(r.field_)}</td>"
        f"<td>{e(r.before)[:80]}</td><td>{e(r.after)[:80]}</td><td>{e(r.reason)}</td></tr>"
        for r in m.revisions)
    objtable = "".join(
        f"<tr><td><code>{e(o.id)}</code></td><td>{e(o.name)}</td>"
        f"<td>{'' if not o.world else '(%.2f, %.2f, %.2f)' % tuple(o.world)}</td>"
        f"<td>{e(', '.join(o.anchors))}</td><td>{e(o.note)}"
        f"{(' · ' + e(o.verified)) if o.verified else (' · depth usable=' + e(str(o.measurement['usable'])) + ', confidence=' + e(str(o.measurement['confidence']))) if o.measurement else ' · quality unknown'}"
        f"</td></tr>" for o in m.objects)

    arows = "".join(
        f"<tr><td>{e(str(c.get('id')))}</td><td>{e(str(c.get('status')))}</td><td>{e(str(c.get('type')))}</td>"
        f"<td>{e(str(c.get('name') or c.get('value') if c.get('value') is not None or c.get('name') else ''))}</td>"
        f"<td>{e(str(c.get('check') or ''))}</td><td>{e(str(c.get('source') or ''))}</td></tr>"
        for c in m.audit_claims)
    audit_html = (f'<h2 style="font-size:.95rem">Audit verdicts</h2><p>{e(audit_summary(m))}</p>'
                  f'<table><thead><tr><th>claim</th><th>status</th><th>type</th><th>value / object</th>'
                  f'<th>check</th><th>source</th></tr></thead><tbody>{arows}</tbody></table>'
                  if m.audit_claims else "")
    doc = f"""<!doctype html>
<meta charset="utf-8">
<title>cognitive map · {e(m.video_key)} · q{e(m.question_id)}</title>
<style>
 body{{font:14px/1.45 ui-sans-serif,system-ui,sans-serif;margin:0;background:#faf9f7;color:#18181a}}
 header{{padding:18px 22px;border-bottom:1px solid #d8d8d4}}
 h1{{font-size:1.05rem;margin:0 0 4px}} .q{{color:#6c7076;max-width:80ch}}
 .strip{{display:flex;gap:14px;overflow-x:auto;padding:20px 22px;align-items:flex-start}}
 .col{{flex:0 0 210px}}
 .vis{{display:flex;flex-direction:column-reverse;gap:6px}}
 figure{{margin:0}} figure img{{width:210px;display:block;border:1px solid #b0b4ba}}
 figcaption{{font-size:.72rem;color:#6c7076}}
 figure.miss{{height:60px;border:1px dashed #b0b4ba;display:grid;place-items:center;
   color:#9a9ea4;font-size:.72rem}}
 .tick{{border-top:2px solid #282a2e;margin-top:8px;padding-top:6px;font-size:.8rem}}
 .evt{{border:1px dashed #b0b4ba;padding:8px;margin-top:8px;font-size:.82rem}}
 .evt .nm{{font-weight:600}} .evt p{{margin:5px 0 0}} .evt .nt{{color:#6c7076}}
 .ob{{font-size:.76rem;color:#3a5f9e;margin-top:3px}}
 section{{padding:0 22px 26px}} table{{border-collapse:collapse;font-size:.8rem;width:100%}}
 th,td{{text-align:left;padding:4px 8px;border-bottom:1px solid #e4e4e0;vertical-align:top}}
 code{{font-size:.9em}}
</style>
<header>
  <h1>Cognitive map &middot; {e(m.video_key)} &middot; question {e(m.question_id)}</h1>
  <div class="q">{e(m.question)}</div>
  {f'<div class="q"><b>Video description:</b> {e(m.video_description)}</div>' if m.video_description else ''}
  <div class="q">{len(anchors)} anchors &middot; {len(m.objects)} objects &middot;
    {len(m.revisions)} revisions &middot; {m.writes} writes &middot;
    {m.duration:.0f}s of video</div>
</header>
<div class="strip">{''.join(rows) or '<p>empty</p>'}</div>
<section>
  {audit_html}
  <h2 style="font-size:.95rem">Objects</h2>
  <table><thead><tr><th>id</th><th>name</th><th>world (m)</th><th>anchors</th><th>note</th></tr>
  </thead><tbody>{objtable or '<tr><td colspan="5">none</td></tr>'}</tbody></table>
  <h2 style="font-size:.95rem;margin-top:22px">Revisions</h2>
  <table><thead><tr><th>step</th><th>target</th><th>field</th><th>before</th><th>after</th>
  <th>why</th></tr></thead>
  <tbody>{revs or '<tr><td colspan="6">none</td></tr>'}</tbody></table>
</section>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    return out


def to_bytes(m: CogMap, tmp: str | Path) -> bytes:
    p, _ = to_png(m, tmp)
    return Path(p).read_bytes()


def zoom_png(m: CogMap, anchor_id: str, out_path: str | Path,
             scale: int = 2) -> tuple[Path, tuple[int, int]]:
    """One anchor's artifacts at `scale` x thumbnail size."""
    a = m.anchor(anchor_id)
    if a is None:
        raise KeyError(anchor_id)
    big = (THUMB[0] * scale, THUMB[1] * scale)
    imgs = [(s, _load(a.visual[s].path, big)) for s in SLOTS if s in a.visual]
    imgs += [(x.caption or x.slot, _load(x.path, big)) for x in a.extra]
    imgs = [(s, im) for s, im in imgs if im is not None]
    if not imgs:
        cv = Image.new("RGB", (big[0], 80), BG)
        ImageDraw.Draw(cv).text((10, 30), f"{anchor_id}: no artifacts attached", fill=INK)
    else:
        W = big[0]
        H = HEADER + len(imgs) * (big[1] + 20)
        cv = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(cv)
        dr.text((8, 8), f"{anchor_id} · t={a.t:.1f}s · {a.event.name or a.label}", fill=INK)
        for i, (lbl, im) in enumerate(imgs):
            y = HEADER + i * (big[1] + 20)
            cv.paste(im, (0, y))
            dr.rectangle([0, y, W - 1, y + big[1]], outline=RULE)
            dr.text((4, y + big[1] + 4), lbl, fill=MUTED)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv.save(out)
    return out, cv.size
