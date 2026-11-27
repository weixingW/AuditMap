"""Tile frames into one labelled image; each tile's label is its addressable id, `r{n}.t{seconds}`."""
from __future__ import annotations

import io
import math

from PIL import Image, ImageDraw, ImageFont

LABEL_H = 22


def _font(size: int = 16):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def tile_id(rid: str, t: float) -> str:
    return f"{rid}.t{float(t):.1f}"


def mosaic(frames: list[dict], rid: str, max_tiles: int = 16,
           tile_long_edge: int = 320) -> tuple[bytes, dict[str, dict]]:
    """`frames` carry `bytes` (encoded image), `frame_index`, `timestamp`. Returns (PNG, tiles)."""
    frames = list(frames)[:max_tiles]
    if not frames:
        raise ValueError("no frames to tile")
    cols = min(4, len(frames))
    rows = math.ceil(len(frames) / cols)
    tw, th = tile_long_edge, int(tile_long_edge * 0.75)
    canvas = Image.new("RGB", (cols * tw, rows * (th + LABEL_H)), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font()
    tiles: dict[str, dict] = {}
    for i, f in enumerate(frames):
        im = Image.open(io.BytesIO(f["bytes"])).convert("RGB")
        im.thumbnail((tw, th))
        x, y = (i % cols) * tw, (i // cols) * (th + LABEL_H)
        canvas.paste(im, (x + (tw - im.width) // 2, y + LABEL_H + (th - im.height) // 2))
        tid = tile_id(rid, f["timestamp"])
        draw.rectangle([x, y, x + tw - 1, y + LABEL_H - 1], fill=(20, 20, 20))
        draw.text((x + 4, y + 2), tid, fill=(255, 230, 0), font=font)
        tiles[tid] = {"frame_index": int(f["frame_index"]), "t": round(float(f["timestamp"]), 3)}
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    return buf.getvalue(), tiles


LETTERS = "ABCDEFGH"
# Seconds around the click where the auditor looks for an object not visible in the clicked frame.
NEIGHBOUR_OFFSETS = (-6, -4, -2, -1, 1, 2, 4, 6)


def neighbour_times(keyframe_times, t: float, offsets=NEIGHBOUR_OFFSETS) -> list[float]:
    """Keyframe times nearest to t+offset, in offset order, without the clicked keyframe or duplicates."""
    kts = [float(x) for x in keyframe_times]
    if not kts:
        return []
    near = lambda x: min(kts, key=lambda k: abs(k - x))  # noqa: E731
    k0, out = near(float(t)), []
    for o in offsets:
        k = near(float(t) + o)
        if k != k0 and k not in out:
            out.append(k)
    return out[:len(LETTERS)]


def ring_times(keyframe_times, t: float, lo: float, hi: float) -> list[float]:
    """Keyframes with lo < |k - t| <= hi, nearest first, without the clicked keyframe; at most 8."""
    kts = sorted({float(x) for x in keyframe_times})
    if not kts:
        return []
    k0 = min(kts, key=lambda k: abs(k - float(t)))
    ring = [k for k in kts if k != k0 and lo < abs(k - float(t)) <= hi]
    return sorted(ring, key=lambda k: (abs(k - float(t)), k))[:len(LETTERS)]


GLOBAL_TILES = 24


def global_grids(keyframe_times, t: float, n: int = GLOBAL_TILES) -> list[list[float]]:
    """Evenly spaced keyframes outside the searched neighbourhood, dealt into grids of at most 8 that each span the
    whole video."""
    kts = sorted({float(x) for x in keyframe_times})
    if not kts:
        return []
    skip = set(neighbour_times(kts, t)) | {min(kts, key=lambda k: abs(k - float(t)))}
    rest = [k for k in kts if k not in skip]
    if len(rest) > n:
        rest = [rest[round(i * (len(rest) - 1) / (n - 1))] for i in range(n)]
    g = math.ceil(len(rest) / len(LETTERS))
    return [rest[i::g] for i in range(g)] if rest else []


def letter_grid(jpegs: list[bytes], long_edge: int = 320, bar: int = 22) -> bytes:
    """Frames as one PNG, 4 tiles per row, each under a dark bar carrying its letter A, B, C, ..."""
    ims = [Image.open(io.BytesIO(j)).convert("RGB") for j in jpegs[:len(LETTERS)]]
    if not ims:
        raise ValueError("no frames to tile")
    w0, h0 = ims[0].size
    s = long_edge / max(w0, h0)
    tw, th = round(w0 * s), round(h0 * s)
    rows = math.ceil(len(ims) / 4)
    canvas = Image.new("RGB", (4 * tw, rows * (th + bar)), "white")
    draw, font = ImageDraw.Draw(canvas), _font()
    for i, im in enumerate(ims):
        x, y = (i % 4) * tw, (i // 4) * (th + bar)
        canvas.paste(im.resize((tw, th)), (x, y + bar))
        draw.rectangle([x, y, x + tw - 1, y + bar - 1], fill=(20, 20, 20))
        draw.text((x + 4, y + 2), LETTERS[i], fill=(255, 230, 0), font=font)
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    return buf.getvalue()
