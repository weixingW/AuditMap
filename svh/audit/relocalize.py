"""Blind identity check: a fresh-context call shown only the frame and the object name, never the agent's point or
reasoning ("where is X?" rather than the yes-biased "is this point on X?").
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.request

SYSTEM = ("Locate the named object in the image. Reply with ONE JSON object and nothing else: "
          '{"u": <0..1>, "v": <0..1>} for a visible pixel on the object (origin top-left, u to '
          'the right, v down), or {"not_visible": true} if the object is not visible.')


SYSTEM_BOX = ("Find every instance of the named object in the image. Reply with ONE JSON object and nothing "
              'else: {"boxes": [[x0, y0, x1, y1], ...]} with one box per visible instance, coordinates '
              'normalised to 0..1000 (origin top-left), or {"not_visible": true} if it is not visible.')


SYSTEM_BOX_PX = ("Find every instance of the named object in the image. Reply with ONE JSON object and nothing "
                 'else: {{"boxes": [[x0, y0, x1, y1], ...]}} with one box per visible instance, coordinates in pixels '
                 "of this {w}x{h} image (origin top-left, x to the right, y down), or {{\"not_visible\": true}} if it is "
                 "not visible.")


def _px(b: list, size: tuple[int, int]) -> list:
    """Pixel box of a (w, h) image -> 0..1."""
    w, h = size
    return [b[0] / w, b[1] / h, b[2] / w, b[3] / h]


def _image_size(data: bytes) -> tuple[int, int] | None:
    try:
        import io
        from PIL import Image
        return Image.open(io.BytesIO(data)).size
    except Exception:                                                  # noqa: BLE001
        return None


def _norm(xs: list) -> list[float] | None:
    """0..1 or the 0..1000 grid (Qwen's native) -> 0..1."""
    try:
        xs = [float(x) for x in xs]
    except (TypeError, ValueError):
        return None
    if any(x > 1 for x in xs):
        xs = [x / 1000 for x in xs]
    return [round(x, 4) for x in xs] if all(0 <= x <= 1 for x in xs) else None


def _json_values(t: str) -> list:
    out, dec, i = [], json.JSONDecoder(), 0
    while i < len(t):
        j = min([k for k in (t.find("{", i), t.find("[", i)) if k >= 0], default=-1)
        if j < 0:
            break
        try:
            v, end = dec.raw_decode(t, j)
            out.append(v)
            i = end
        except json.JSONDecodeError:
            i = j + 1
    return out


def _yx(b: list) -> list:
    """[ymin, xmin, ymax, xmax] -> [xmin, ymin, xmax, ymax]."""
    return [b[1], b[0], b[3], b[2]]


def parse_reply(text: str, yx: bool = False, size: tuple[int, int] | None = None) -> dict | None:
    """Parsed checker reply, or None if unreadable (never raises). `yx`: y-first boxes; `size`: pixel boxes."""
    try:
        return _parse_reply(text, yx, size)
    except Exception:                  # noqa: BLE001
        return None


def _parse_reply(text: str, yx: bool = False, size: tuple[int, int] | None = None) -> dict | None:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    t = re.sub(r'("boxes"\s*:\s*\[\s*-?[\d.]+\s*(?:,\s*-?[\d.]+\s*){3}\])\]', r"\1", t)
    for d in _json_values(t):
        if isinstance(d, list) and d and all(isinstance(x, dict) for x in d):
            d = {"boxes": [x.get("bbox_2d") or x.get("box") for x in d]}
        if isinstance(d, dict) and isinstance(d.get("boxes"), list) and len(d["boxes"]) == 4 \
                and all(isinstance(x, (int, float)) for x in d["boxes"]):
            d = {"boxes": [d["boxes"]]}               # one box written without its outer brackets
        if not isinstance(d, dict):
            continue
        if d.get("not_visible") is True:
            return {"not_visible": True}
        raw = d.get("boxes") if "boxes" in d else ([d["box"]] if "box" in d else
                                                   [d["bbox_2d"]] if "bbox_2d" in d else None)
        if raw is not None:
            def one(x):
                x = _yx(x) if yx else x
                if size:
                    try:
                        x = _px([float(v) for v in x], size)
                    except (TypeError, ValueError):
                        return None
                    return [round(v, 4) for v in x] if all(0 <= v <= 1 for v in x) else None
                return _norm(x)
            boxes = [b for b in (one(x) if isinstance(x, list) and len(x) == 4 else None for x in raw) if b]
            boxes = [b for b in boxes if b[0] < b[2] and b[1] < b[3]]
            return {"boxes": boxes} if boxes else ({"not_visible": True} if raw == [] else None)
        if "u" in d and "v" in d:
            uv = _norm([d["u"], d["v"]])
            return {"u": uv[0], "v": uv[1]} if uv else None
    return None


def _budget(default: int) -> int:
    """Checker output budget; SVH_AUDIT_CHECKER_MAX_TOKENS raises it for checkers that think despite
    enable_thinking=False."""
    v = os.environ.get("SVH_AUDIT_CHECKER_MAX_TOKENS", "").strip()
    return int(v) if v.isdigit() and int(v) > 0 else default


class Relocalizer:
    """Checker call through the gateway on its own session, apart from the agent's budget, eviction and map."""

    def __init__(self, gateway: str, model: str, session: str, timeout: float = 120.0,
                 kind: str = "point", url: str | None = None):
        # kind "point": one pixel, compared in 3D at 0.5 m; "box": the agent's pixel must fall in an instance's box.
        # url: a separate checker endpoint, for a checker that is not the agent's model.
        self.url = url or f"{gateway.rstrip('/')}/s/{session}/v1/chat/completions"
        self.model, self.timeout, self.kind = model, timeout, kind
        # Gemma writes boxes y-first whatever the prompt asks; SVH_AUDIT_BOX_ORDER overrides.
        order = os.environ.get("SVH_AUDIT_BOX_ORDER", "").strip().lower()
        self.yx = order == "yxyx" or (order != "xyxy" and "gemma" in str(model).lower())
        # Claude answers boxes in pixels whatever the prompt asks, so it is asked for pixels of the stated size;
        # other checkers use the 0..1000 grid. SVH_AUDIT_BOX_UNITS (pixel|grid1000) overrides.
        units = os.environ.get("SVH_AUDIT_BOX_UNITS", "").strip().lower()
        m = str(model).lower()
        self.pixels = units == "pixel" or (units != "grid1000" and ("claude" in m or "opus" in m))

    def _px_size(self, frame_jpeg: bytes) -> tuple[int, int] | None:
        return _image_size(frame_jpeg) if self.pixels and self.kind == "box" else None

    def request_body(self, frame_jpeg: bytes, name: str) -> dict:
        size = self._px_size(frame_jpeg)
        system = SYSTEM if self.kind == "point" else SYSTEM_BOX_PX.format(w=size[0], h=size[1]) if size else SYSTEM_BOX
        return {"model": self.model, "temperature": 0, "max_tokens": _budget(64 if self.kind == "point" else 200),
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": [
                        {"type": "text", "text": f"Object: {name}"},
                        {"type": "image_url", "image_url": {
                            "url": "data:image/jpeg;base64,"
                                   + base64.b64encode(frame_jpeg).decode()}}]}]}

    def locate(self, frame_jpeg: bytes, name: str) -> dict:
        body = self.request_body(frame_jpeg, name)
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except Exception as exc:                                     # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        p = parse_reply(raw, self.yx, self._px_size(frame_jpeg))
        if p is None:
            return {"ok": True, "unparsed": True, "raw": raw[:300]}
        return {"ok": True, **p, "raw": raw[:300]}


# A second look that is shown the click circled, since a loose blind box can pass a click on the background.
SYSTEM_CONFIRM = ("You check one claim about an image. Reply with ONE JSON object only: "
                  '{"visible": "yes"|"no", "on_object": "yes"|"no"}.')


def draw_marker(jpeg: bytes, uv: tuple[float, float]) -> bytes:
    import io

    from PIL import Image, ImageDraw
    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = im.size
    u, v = float(uv[0]) * w, float(uv[1]) * h
    r = max(6, round(min(w, h) * 0.03)) if min(w, h) >= 200 else 9
    ImageDraw.Draw(im).ellipse([u - r, v - r, u + r, v + r], outline=(255, 0, 0), width=max(3, r // 3))
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=90)
    return out.getvalue()


def draw_forced(jpeg: bytes, uv: tuple[float, float] | None, boxes: list) -> bytes:
    """The checked frame with the click as a red ring (skipped when uv is None) and the checker's boxes in green."""
    import io

    from PIL import Image, ImageDraw
    im = Image.open(io.BytesIO(draw_marker(jpeg, uv) if uv is not None else jpeg)).convert("RGB")
    w, h = im.size
    d = ImageDraw.Draw(im)
    for b in boxes or []:
        d.rectangle([float(b[0]) * w, float(b[1]) * h, float(b[2]) * w, float(b[3]) * h],
                    outline=(0, 255, 0), width=max(3, round(min(w, h) * 0.008)))
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=90)
    return out.getvalue()


def parse_confirm(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    yn = lambda x: True if str(x).lower() == "yes" else False if str(x).lower() == "no" else None  # noqa: E731
    return {"visible": yn(d.get("visible")), "on_object": yn(d.get("on_object"))}


def _confirm(self, frame_jpeg: bytes, name: str, uv) -> dict:
    img = draw_marker(frame_jpeg, uv)
    body = {"model": self.model, "temperature": 0, "max_tokens": _budget(60),
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": SYSTEM_CONFIRM},
                         {"role": "user", "content": [
                             {"type": "text", "text": f'Object: "{name}". Is at least part of it visible in this frame '
                                                      f"(partial or edge views count)? A red circle is drawn on the frame: "
                                                      f"is the centre of the red circle on that object?"},
                             {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                                 + base64.b64encode(img).decode()}}]}]}
    req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            raw = json.loads(r.read())["choices"][0]["message"]["content"] or ""
    except Exception as exc:                                     # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    p = parse_confirm(raw)
    return {"ok": p is not None, **(p or {}), "raw": raw[:300]}


Relocalizer.confirm = _confirm


# Pick the neighbouring keyframe that shows the object from one lettered mosaic. Its box is only a hint; the box that
# counts comes from locate() on the full frame.
SYSTEM_TILE = ("The image is a grid of frames from one indoor video. Each tile has a letter label in a dark bar above it. "
               "Find the named object. Reply with ONE JSON object and nothing else: {\"tile\": \"<letter>\", \"box\": [x0, y0, x1, y1]} "
               "for the tile where the object is most clearly and fully visible, the box in THAT tile's own image coordinates "
               "normalised to 0..1000 (origin top-left of the tile picture, below its label bar), or {\"not_visible\": true} "
               "if no tile shows it.")
LETTERS = "ABCDEFGH"


def parse_tile(text: str, n: int, yx: bool = False) -> dict | None:
    """{"tile": letter, "box": [0..1]*4 or None}, or None for not visible, unreadable or a nonexistent tile."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    for d in _json_values(t):
        if not isinstance(d, dict):
            continue
        if d.get("not_visible") is True:
            return None
        tile = str(d.get("tile", "")).strip().upper()[:1]
        if not tile or tile not in LETTERS[:n]:
            return None
        box = d.get("box")
        box = _norm(_yx(box) if yx else box) if isinstance(box, list) and len(box) == 4 else None
        return {"tile": tile, "box": box if box and box[0] < box[2] and box[1] < box[3] else None}
    return None


def _pick_tile(self, mosaic_png: bytes, name: str, n: int) -> dict | None:
    body = {"model": self.model, "temperature": 0, "max_tokens": _budget(200),
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": SYSTEM_TILE},
                         {"role": "user", "content": [
                             {"type": "text", "text": f"Object: {name}"},
                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                                                                 + base64.b64encode(mosaic_png).decode()}}]}]}
    req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            raw = json.loads(r.read())["choices"][0]["message"]["content"] or ""
    except Exception:                                            # noqa: BLE001
        return None
    return parse_tile(raw, n, self.yx)


Relocalizer.pick_tile = _pick_tile
