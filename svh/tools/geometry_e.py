"""Geometry tools over a cached Pi3X reconstruction (CPU only), returned as annotated images.

Tools take timestamps in seconds and snap to the nearest reconstructed keyframe, reporting the one used.
Every 3D point a tool accepts or returns is in the room frame (`Recon.to_room`).
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Sequential blue ramp, light -> dark.
_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
         "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
_INK = "#0b0b0b"
_MUTED = "#6f6e69"
_ACCENT = "#eb6834"      # marks the agent asked for
_CAMPATH = "#e34948"

CONF_MIN = 128           # uint8; 0.5 probability



def _plain(obj):
    """Coerce numpy scalars/arrays to built-ins so an info dict is always JSON-safe."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    return obj

def _hex2rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


_RAMP = np.array([_hex2rgb(h) for h in _BLUE], dtype=np.uint8)


@dataclass
class Recon:
    """A cached reconstruction of one video, queried on CPU."""
    points: np.ndarray        # N,H,W,3 float16, world metres
    conf: np.ndarray          # N,H,W uint8
    poses: np.ndarray         # N,4,4 float32 camera-to-world (OpenCV)
    up: np.ndarray            # gravity-up unit vector
    e1: np.ndarray            # horizontal basis
    e2: np.ndarray
    timestamps: np.ndarray    # source-video seconds of each keyframe
    meta: dict

    @classmethod
    def load(cls, path: str | Path, align: bool = True) -> "Recon":
        """Load a cached reconstruction.

        Bake `meta.align_deg` into the cache offline: the alignment sweep is slow enough at load time that Codex
        gives up on the MCP server's startup.
        """
        z = np.load(str(path), allow_pickle=True)
        r = cls(points=z["points"], conf=z["conf"], poses=z["poses"],
                up=z["up"], e1=z["e1"], e2=z["e2"],
                timestamps=z["timestamps"], meta=json.loads(str(z["meta"])))
        if align and r.meta.get("align_deg") is None:
            r.align_to_room()
        return r

    def align_to_room(self, samples: int = 300_000) -> float:
        """Rotate the horizontal basis onto the room's walls (minimum bounding-box area), so the grid reads along
        them. Returns the rotation applied, in degrees."""
        P, h = self.confident()
        band = (h > self.floor + 0.15) & (h < min(self.ceiling - 0.1, self.floor + 2.2))
        Q = P[band]
        if len(Q) < 500:
            return 0.0
        if len(Q) > samples:
            Q = Q[np.random.default_rng(0).choice(len(Q), samples, replace=False)]
        uv = self.uv(Q)
        best, best_a = None, 0.0
        for deg in np.arange(0, 90, 0.5):
            a = np.deg2rad(deg)
            c, s = np.cos(a), np.sin(a)
            x = uv[:, 0] * c + uv[:, 1] * s
            y = -uv[:, 0] * s + uv[:, 1] * c
            lo = np.percentile(np.stack([x, y], 1), 2, axis=0)
            hi = np.percentile(np.stack([x, y], 1), 98, axis=0)
            area = float(np.prod(hi - lo))
            if best is None or area < best:
                best, best_a = area, deg
        a = np.deg2rad(best_a)
        c, s = np.cos(a), np.sin(a)
        e1n = self.e1 * c + self.e2 * s
        e2n = -self.e1 * s + self.e2 * c
        self.e1, self.e2 = e1n.astype(np.float32), e2n.astype(np.float32)
        uv2 = self.uv(Q)
        lo, hi = np.percentile(uv2, [2, 98], axis=0)
        self.meta["footprint_wd"] = (hi - lo).tolist()
        self.meta["area_rect"] = float(np.prod(hi - lo))
        self.meta["align_deg"] = float(best_a)
        return float(best_a)

    def nearest(self, timestamp: float) -> int:
        return int(np.argmin(np.abs(self.timestamps - float(timestamp))))

    def frame_time(self, k: int) -> float:
        return float(self.timestamps[k])

    @property
    def floor(self) -> float:
        return float(self.meta["floor"])

    @property
    def ceiling(self) -> float:
        return float(self.meta["ceiling"])

    def heights(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self.up

    def confident(self, k: int | None = None):
        """World points above the confidence floor, with their heights."""
        pts = self.points if k is None else self.points[k]
        cf = self.conf if k is None else self.conf[k]
        m = cf >= CONF_MIN
        P = pts[m].astype(np.float32)
        return P, self.heights(P)

    def uv(self, P: np.ndarray) -> np.ndarray:
        """Project world points onto the horizontal plane."""
        return np.stack([P @ self.e1, P @ self.e2], axis=1)

    def to_room(self, P) -> np.ndarray:
        """Reconstruction coordinates -> the room frame, the only frame an agent sees.

        x, y are `uv` (the axes of the birdseye_map grid), z is height above the floor; right-handed with z up, so
        x right / y up reads as a floor plan seen from above. The raw first-camera frame would read mirrored.
        """
        P = np.asarray(P, np.float32)
        return np.stack([P @ self.e1, P @ self.e2, P @ self.up - self.floor], axis=-1)

    def from_room(self, Q) -> np.ndarray:
        """Inverse of `to_room`: (e1, e2, up) is orthonormal, so this is its transpose."""
        Q = np.asarray(Q, np.float32)
        if Q.shape[-1] != 3:
            raise ValueError(f"a point must be [x, y, z] in metres, got {Q.tolist()}")
        return (Q[..., 0:1] * self.e1 + Q[..., 1:2] * self.e2
                + (Q[..., 2:3] + self.floor) * self.up).astype(np.float32)

    def pixel_to_world(self, k: int, u: float, v: float) -> tuple[np.ndarray, float]:
        """(u, v) in normalised [0, 1] image coordinates -> (world point, confidence)."""
        H, W = self.points.shape[1:3]
        j = int(np.clip(round(v * (H - 1)), 0, H - 1))
        i = int(np.clip(round(u * (W - 1)), 0, W - 1))
        return self.points[k, j, i].astype(np.float32), float(self.conf[k, j, i]) / 255.0

    def scale_check(self) -> dict:
        """Plausibility of metric scale from camera and ceiling heights; not a calibration."""
        h = float(self.meta["cam_height"])
        ceil = self.ceiling - self.floor
        ok = 1.1 <= h <= 1.9 and 1.9 <= ceil <= 3.6
        # Not "note": tools spread this dict after their own keys and would lose theirs.
        return {"camera_height_m": round(h, 2), "ceiling_height_m": round(ceil, 2),
                "scale_plausible": bool(ok),
                "scale_note": ("camera height and ceiling height are both in the expected range "
                         "for handheld indoor capture; this is a plausibility check, "
                         "not an independent calibration of metric scale"
                         if ok else
                         "camera or ceiling height is outside the expected range; "
                         "independently check metric scale before relying on distances "
                         "from this reconstruction")}


# Coarser cells inflate a thin room; finer ones let scan noise punch holes the closing cannot bridge.
OCC_CELL_M = 0.10


def plan_measure(uv: np.ndarray, window_lo=None, window_hi=None,
                 cell: float = OCC_CELL_M) -> dict:
    """Area, extent and clipping of horizontal (u, v) points.

    area_m2 is the 1-99 percentile bounding rectangle, which tracks room-size labels better than the occupancy
    area (furniture and walls occlude counted floor). extent_m is the span of the data, not of the padded window.
    clipped_fraction is the share of points outside the drawn window, which the renderers clip onto its border.
    """
    from scipy import ndimage

    empty = {"area_m2": 0.0, "rect_area_m2": 0.0, "occupied_area_m2": 0.0,
             "extent_m": [0.0, 0.0], "clipped_fraction": 0.0}
    if uv.size == 0:
        return empty

    p1 = np.percentile(uv, 1, axis=0)
    p99 = np.percentile(uv, 99, axis=0)
    extent = np.maximum(p99 - p1, 0.0)
    rect = float(np.prod(extent))

    inside = uv[(uv[:, 0] >= p1[0]) & (uv[:, 0] <= p99[0])
                & (uv[:, 1] >= p1[1]) & (uv[:, 1] <= p99[1])]
    if len(inside) < 40:
        inside = uv

    nx = max(1, int(np.ceil(extent[0] / cell)) + 1)
    ny = max(1, int(np.ceil(extent[1] / cell)) + 1)
    if nx * ny > 4_000_000:
        # A pathological reconstruction can span hundreds of metres; skip the grid rather than allocate gigabytes.
        occ = None
    else:
        gx = np.clip(((inside[:, 0] - p1[0]) / cell).astype(np.int32), 0, nx - 1)
        gy = np.clip(((inside[:, 1] - p1[1]) / cell).astype(np.int32), 0, ny - 1)
        grid = np.zeros((ny, nx), bool)
        grid[gy, gx] = True
        grid = ndimage.binary_fill_holes(
            ndimage.binary_closing(grid, np.ones((3, 3), bool)))
        occ = float(grid.sum()) * cell * cell

    clipped = 0.0
    if window_lo is not None and window_hi is not None:
        wl, wh = np.asarray(window_lo, float), np.asarray(window_hi, float)
        out = ((uv[:, 0] < wl[0]) | (uv[:, 0] > wh[0])
               | (uv[:, 1] < wl[1]) | (uv[:, 1] > wh[1]))
        clipped = float(out.mean())

    info = {"area_m2": round(rect, 2),
            "rect_area_m2": round(rect, 2),
            "extent_m": [round(float(extent[0]), 2), round(float(extent[1]), 2)],
            "clipped_fraction": round(clipped, 4)}
    if occ is None:
        info["occupied_area_m2"] = None
        info["occupancy_note"] = "extent too large for an occupancy grid"
    else:
        info["occupied_area_m2"] = round(occ, 2)
    return info


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _ramp_rgb(t: np.ndarray) -> np.ndarray:
    """t in [0,1] -> RGB from the sequential blue ramp (light = near/low)."""
    idx = np.clip((t * (len(_RAMP) - 1)).round().astype(np.int32), 0, len(_RAMP) - 1)
    return _RAMP[idx]


def _font(size: int = 13):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _legend(draw, x, y, w, h, lo_txt, hi_txt, label):
    """Horizontal ramp legend, so a colour reads back as a number."""
    for i in range(w):
        c = tuple(_ramp_rgb(np.array([i / max(1, w - 1)]))[0])
        draw.line([(x + i, y), (x + i, y + h)], fill=c)
    draw.rectangle([x, y, x + w, y + h], outline=_MUTED)
    f = _font(12)
    draw.text((x, y + h + 4), lo_txt, fill=_INK, font=f)
    tw = draw.textlength(hi_txt, font=f)
    draw.text((x + w - tw, y + h + 4), hi_txt, fill=_INK, font=f)
    draw.text((x, y - 16), label, fill=_MUTED, font=f)


def depth_overlay(rec: Recon, frame_rgb: np.ndarray, timestamp: float) -> tuple[bytes, dict]:
    """The frame with metric depth as a colour map and a labelled legend."""
    from PIL import Image, ImageDraw
    k = rec.nearest(timestamp)
    cam = rec.poses[k][:3, 3]
    P = rec.points[k].astype(np.float32)
    d = np.linalg.norm(P - cam, axis=-1)
    cf = rec.conf[k]

    good = cf >= CONF_MIN
    if good.sum() < 50:
        raise ValueError("this keyframe has almost no confident geometry")
    lo, hi = np.percentile(d[good], [2, 98])
    t = np.clip((d - lo) / max(1e-6, hi - lo), 0, 1)
    rgb = _ramp_rgb(t)
    rgb[~good] = (170, 170, 165)                       # untrusted pixels

    H, W = rgb.shape[:2]
    base = Image.fromarray(np.asarray(frame_rgb)).resize((W, H))
    blend = Image.blend(base.convert("RGB"), Image.fromarray(rgb), 0.68)

    pad_b = 52
    canvas = Image.new("RGB", (W, H + pad_b), "#fcfcfb")
    canvas.paste(blend, (0, 0))
    dr = ImageDraw.Draw(canvas)
    _legend(dr, 12, H + 20, min(240, W - 130), 10,
            f"{lo:.1f} m", f"{hi:.1f} m", "distance from camera")
    dr.text((W - 118, H + 20), f"t = {rec.frame_time(k):.1f}s", fill=_MUTED, font=_font(12))
    info = {"timestamp_used": round(rec.frame_time(k), 2),
            "depth_range_m": [round(float(lo), 2), round(float(hi), 2)],
            "confident_fraction": round(float(good.mean()), 3),
            "grey_pixels_mean": "geometry not trusted here",
            **rec.scale_check()}
    return _png(canvas), _plain(info)


def scaled_frame(rec: Recon, frame_rgb: np.ndarray, timestamp: float,
                 spacing: float = 0.5) -> tuple[bytes, dict]:
    """The frame with labelled iso-distance contours every `spacing` m, plus a floor grid where the floor is
    visible (most keyframes do not see it, so the contours are the primary annotation)."""
    from PIL import Image, ImageDraw
    k = rec.nearest(timestamp)
    P = rec.points[k].astype(np.float32)
    cf = rec.conf[k]
    H, W = cf.shape
    good = cf >= CONF_MIN
    cam = rec.poses[k][:3, 3]
    d = np.linalg.norm(P - cam, axis=-1)

    base = Image.fromarray(np.asarray(frame_rgb)).resize((W, H)).convert("RGB")
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)

    dmax = float(np.percentile(d[good], 98)) if good.any() else 0.0
    rings = []
    band = max(0.02, spacing * 0.06)
    r = spacing
    while r < dmax and len(rings) < 24:
        sel = good & (np.abs(d - r) < band)
        n = int(sel.sum())
        if n > 25:
            ys, xs = np.nonzero(sel)
            for x, y in zip(xs, ys):
                dr.point((int(x), int(y)), fill=(42, 120, 214, 210))
            row = int(np.median(ys))
            rx = int(np.median(xs[ys == row])) if (ys == row).any() else int(np.median(xs))
            dr.text((rx + 3, row - 6), f"{r:.1f}", fill=(11, 11, 11, 235), font=_font(11))
            rings.append(round(r, 2))
        r += spacing

    floor_band = (np.abs(rec.heights(P) - rec.floor) < 0.12) & good
    grid_px = int(floor_band.sum())
    if grid_px > 200:
        uv1 = P @ rec.e1
        uv2 = P @ rec.e2
        for arr in (uv1, uv2):
            rr = np.mod(arr, spacing)
            line = floor_band & ((rr < 0.025) | (rr > spacing - 0.025))
            ys, xs = np.nonzero(line)
            for x, y in zip(xs, ys):
                dr.point((int(x), int(y)), fill=(235, 104, 52, 200))

    out = Image.alpha_composite(base.convert("RGBA"), over).convert("RGB")
    pad_b = 48
    canvas = Image.new("RGB", (W, H + pad_b), "#fcfcfb")
    canvas.paste(out, (0, 0))
    dr2 = ImageDraw.Draw(canvas)
    f = _font(12)
    dr2.text((12, H + 10), f"blue contours: distance from camera, every {spacing:.1f} m "
                           f"(labelled in metres)", fill=_INK, font=f)
    dr2.text((12, H + 27),
             (f"orange: floor grid, {spacing:.1f} m squares" if grid_px > 200
              else "the floor is not visible in this frame, so no floor grid is drawn")
             + f" · t = {rec.frame_time(k):.1f}s", fill=_MUTED, font=f)
    info = {"timestamp_used": round(rec.frame_time(k), 2),
            "contour_spacing_m": spacing, "contours_drawn_m": rings,
            "floor_visible": grid_px > 200, "floor_pixels": grid_px,
            "depth_range_m": [round(float(np.percentile(d[good], 2)), 2),
                              round(dmax, 2)] if good.any() else None,
            "note": ("read a distance by finding which contours a thing sits between; "
                     "the floor grid, when present, measures along the floor"),
            **rec.scale_check()}
    return _png(canvas), _plain(info)


# Camera poses on the floor plan (SVH_CAMERA_TOOLS=1, for multi-view stills).
# heading_deg: 0 = map up (+y), 90 = map right (+x), clockwise.
def _keyframe(rec: "Recon", t: float) -> int:
    return int(np.argmin(np.abs(np.asarray(rec.timestamps, np.float64) - float(t))))


def _floor_dir(rec: "Recon", k: int) -> np.ndarray:
    f = np.asarray(rec.poses[k][:3, 2], np.float64)
    v = np.array([f @ rec.e1, f @ rec.e2], np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([0.0, 1.0])


def _heading_deg(v: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(v[0], v[1])) % 360.0)


def camera_cards(rec: "Recon", max_n: int = 12) -> list[dict]:
    """Up to max_n keyframe cameras, evenly spaced: time, floor-plan position (room x, y) and facing."""
    n = len(rec.poses)
    idx = np.unique(np.linspace(0, n - 1, min(max_n, n)).round().astype(int)) if n else []
    out = []
    for k in idx:
        c = np.asarray(rec.poses[k][:3, 3], np.float64)
        out.append({"t": round(float(rec.timestamps[k]), 2),
                    "xy": [round(float(c @ rec.e1), 2), round(float(c @ rec.e2), 2)],
                    "heading_deg": round(_heading_deg(_floor_dir(rec, k)), 1)})
    return out


def camera_motion(rec: "Recon", t_from: float, t_to: float) -> dict:
    """How the camera moved from the keyframe nearest t_from to the one nearest t_to, measured in the EARLIER view's own
    facing on the floor: forward_m along it, right_m to its right (negative = left), turn_right_deg the change of
    facing (negative = turned left), up_m the height change."""
    k0, k1 = _keyframe(rec, t_from), _keyframe(rec, t_to)
    c0 = np.asarray(rec.poses[k0][:3, 3], np.float64); c1 = np.asarray(rec.poses[k1][:3, 3], np.float64)
    d = c1 - c0
    dxy = np.array([d @ rec.e1, d @ rec.e2])
    f0, f1 = _floor_dir(rec, k0), _floor_dir(rec, k1)
    r0 = np.array([f0[1], -f0[0]])
    fwd, right, up = float(dxy @ f0), float(dxy @ r0), float(d @ rec.up)
    turn = -float(np.degrees(np.arctan2(f0[0] * f1[1] - f0[1] * f1[0], float(f0 @ f1))))
    t0, t1 = round(float(rec.timestamps[k0]), 2), round(float(rec.timestamps[k1]), 2)
    parts = []
    if abs(right) >= 0.05:
        parts.append(f"{abs(right):.2f} m to the {'RIGHT' if right > 0 else 'LEFT'}")
    if abs(fwd) >= 0.05:
        parts.append(f"{abs(fwd):.2f} m {'FORWARD' if fwd > 0 else 'BACKWARD'}")
    move = " and ".join(parts) if parts else "almost not at all (under 5 cm)"
    rot = (f"turned {abs(turn):.0f} degrees to the {'RIGHT' if turn > 0 else 'LEFT'}" if abs(turn) >= 5
           else "kept facing the same way (under 5 degrees)")
    summary = (f"From t={t0}s to t={t1}s the camera moved {move}, measured relative to the direction it faced at "
               f"t={t0}s, and {rot}.")
    return {"from_t": t0, "to_t": t1, "forward_m": round(fwd, 2), "right_m": round(right, 2), "up_m": round(up, 2),
            "distance_m": round(float(np.linalg.norm(dxy)), 2), "turn_right_deg": round(turn, 1),
            "from_heading_deg": round(_heading_deg(f0), 1), "to_heading_deg": round(_heading_deg(f1), 1),
            "summary": summary,
            "note": ("Directions come from the reconstructed camera poses; metres follow the reconstruction's scale, "
                     "so trust the sign and rough size more than the exact number.")}


def view_relations(rec: "Recon", t_from: float) -> dict:
    """Where every other view looks, relative to the facing of the view nearest t_from (for multi-view object
    sets around a shared central object)."""
    k0 = _keyframe(rec, t_from)
    t0 = round(float(rec.timestamps[k0]), 2)
    views = []
    for card in camera_cards(rec):
        if abs(card["t"] - t0) < 1e-6:
            continue
        m = camera_motion(rec, t0, card["t"])
        turn = m["turn_right_deg"]
        if abs(turn) < 45:
            where, meaning = "the same way as you", "what it shows beyond the central object lies in FRONT of you, behind the object"
        elif abs(turn) >= 135:
            where, meaning = "back at you", "what it shows beyond the central object lies BEHIND you"
        elif turn < 0:
            where, meaning = "your LEFT", "what it shows beyond the central object lies to your LEFT"
        else:
            where, meaning = "your RIGHT", "what it shows beyond the central object lies to your RIGHT"
        side = "right" if m["right_m"] > 0 else "left"
        views.append({"t": card["t"], "turn_right_deg": turn, "looks_toward": where, "meaning": meaning,
                      "taken_from": f"{abs(m['right_m']):.2f} m to your {side}, {m['forward_m']:+.2f} m forward"})
    return {"from_t": t0, "views": views,
            "note": ("Read 'left / right of X from image k' by standing at image k: the view that looks toward your LEFT shows "
                     "your left side beyond X. Directions come from camera poses and do not depend on the reconstruction's scale.")}

def birdseye_map(rec: Recon, mark: list | None = None, show_camera_path: bool = True,
                 px_per_m: int = 46, rooms=None, cameras: bool = False) -> tuple[bytes, dict]:
    """Top-down view with a labelled 1 m grid and the camera path; colour encodes height above the floor."""
    from PIL import Image, ImageDraw
    P, h = rec.confident()
    band = (h > rec.floor + 0.05) & (h < rec.ceiling - 0.05)
    P, h = P[band], h[band]
    uv = rec.uv(P)

    lo = np.percentile(uv, 1, axis=0) - 0.4
    hi = np.percentile(uv, 99, axis=0) + 0.4
    span = np.maximum(hi - lo, 1.0)
    Wpx, Hpx = int(span[0] * px_per_m), int(span[1] * px_per_m)
    Wpx, Hpx = min(max(Wpx, 260), 1100), min(max(Hpx, 260), 1100)
    sx, sy = Wpx / span[0], Hpx / span[1]

    img = np.full((Hpx, Wpx, 3), 252, np.uint8)
    xi = np.clip(((uv[:, 0] - lo[0]) * sx).astype(np.int32), 0, Wpx - 1)
    yi = np.clip((Hpx - 1 - (uv[:, 1] - lo[1]) * sy).astype(np.int32), 0, Hpx - 1)
    t = np.clip((h - rec.floor) / max(0.5, rec.ceiling - rec.floor), 0, 1)
    # higher points last, so walls stay over floor
    order = np.argsort(t)
    img[yi[order], xi[order]] = _ramp_rgb(t[order])

    pad_l, pad_b, pad_t = 46, 84, 26        # bottom band holds ticks and the legend
    canvas = Image.new("RGB", (Wpx + pad_l + 14, Hpx + pad_b + pad_t), "#fcfcfb")
    canvas.paste(Image.fromarray(img), (pad_l, pad_t))
    dr = ImageDraw.Draw(canvas)
    f = _font(12)

    for m in range(int(np.floor(lo[0])), int(np.ceil(hi[0])) + 1):
        x = pad_l + (m - lo[0]) * sx
        if not (pad_l <= x <= pad_l + Wpx): continue
        dr.line([(x, pad_t), (x, pad_t + Hpx)], fill="#e1e0d9")
        dr.text((x - 6, pad_t + Hpx + 6), f"{m}", fill=_MUTED, font=f)
    for m in range(int(np.floor(lo[1])), int(np.ceil(hi[1])) + 1):
        y = pad_t + Hpx - (m - lo[1]) * sy
        if not (pad_t <= y <= pad_t + Hpx): continue
        dr.line([(pad_l, y), (pad_l + Wpx, y)], fill="#e1e0d9")
        dr.text((6, y - 7), f"{m}", fill=_MUTED, font=f)
    dr.rectangle([pad_l, pad_t, pad_l + Wpx, pad_t + Hpx], outline="#c3c2b7")

    def to_px(w):
        p = np.asarray(w, np.float32)
        return (pad_l + (float(p @ rec.e1) - lo[0]) * sx,
                pad_t + Hpx - (float(p @ rec.e2) - lo[1]) * sy)

    if show_camera_path:
        pts = [to_px(c) for c in rec.poses[:, :3, 3]]
        dr.line(pts, fill=_CAMPATH, width=2)
        dr.ellipse([pts[0][0] - 4, pts[0][1] - 4, pts[0][0] + 4, pts[0][1] + 4],
                   fill=_CAMPATH)
        for card in (camera_cards(rec) if cameras else []):
            k = _keyframe(rec, card["t"]); x0, y0 = to_px(rec.poses[k][:3, 3]); fd = _floor_dir(rec, k)
            x1, y1 = x0 + fd[0] * 0.35 * sx, y0 - fd[1] * 0.35 * sy
            dr.line([(x0, y0), (x1, y1)], fill=_CAMPATH, width=3)
            dr.ellipse([x1 - 3, y1 - 3, x1 + 3, y1 + 3], fill=_CAMPATH)
            dr.ellipse([x0 - 5, y0 - 5, x0 + 5, y0 + 5], outline=_CAMPATH, width=2, fill="#fcfcfb")
            dr.text((x0 + 7, y0 + 3), f"t={card['t']:g}", fill=_CAMPATH, font=_font(13))


    if rooms is not None and rooms.n > 1:
        for x, y in rooms.boundary_xy():
            px, py = pad_l + (x - lo[0]) * sx, pad_t + Hpx - (y - lo[1]) * sy
            dr.ellipse([px - 1.5, py - 1.5, px + 1.5, py + 1.5], fill="#7b3fa0")
        for name, (x, y) in rooms.centroids().items():
            px, py = pad_l + (x - lo[0]) * sx, pad_t + Hpx - (y - lo[1]) * sy
            dr.text((px - 9, py - 8), name, fill="#7b3fa0", font=_font(16))

    marks_out = []
    for n, w in enumerate(mark or []):
        x, y = to_px(rec.from_room(w))                  # marks are room coordinates
        dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=_ACCENT, outline="#fcfcfb")
        dr.text((x + 9, y - 7), chr(65 + n), fill=_INK, font=_font(14))
        marks_out.append({"label": chr(65 + n), "world": [round(float(c), 2) for c in w]})

    dr.text((pad_l, 6), "top-down · 1 m grid · red = camera path" + (", circles = cameras with facing arrows and times" if cameras else ""), fill=_INK, font=f)
    _legend(dr, pad_l, pad_t + Hpx + 46, min(200, Wpx - 120), 9,
            "floor", f"{rec.ceiling - rec.floor:.1f} m up", "colour = height above floor")

    meas = plan_measure(uv, window_lo=lo, window_hi=hi)
    info = {"grid_spacing_m": 1.0, "metres_per_pixel": round(1.0 / sx, 4),
            "map_origin_m": [round(float(lo[0]), 2), round(float(lo[1]), 2)],
            # The drawn window, padded 0.4 m per side; `extent_m` is the data.
            "window_wd_m": [round(float(span[0]), 2), round(float(span[1]), 2)],
            "marks": marks_out, "points_drawn": int(len(P)),
            **meas,
            "area_note": ("area_m2 is the floor area of everything between floor and ceiling, "
                          "measured as the bounding rectangle of the reconstructed extent. On "
                          "this benchmark it is the best single estimator of room size "
                          "(median 0.96x of the true value). occupied_area_m2 traces the "
                          "occupied polygon instead and runs ~18% low, because furniture and "
                          "walls occlude floor that still counts. Prefer area_m2 unless the "
                          "space is strongly L-shaped, and if you depart from it, say why."),
            **rec.scale_check()}
    if cameras:
        info["cameras"] = camera_cards(rec)
        info["cameras_note"] = ("each camera's room x, y and facing: heading_deg 0 = map up (+y), 90 = map right "
                                "(+x), clockwise; camera_motion gives the move between two of them in the earlier one's frame")
    return _png(canvas), _plain(info)


def elevation_slice(rec: Recon, height_from: float, height_to: float,
                    px_per_m: int = 46) -> tuple[bytes, dict]:
    """Top-down view of one horizontal slab (heights above the floor), to separate furniture from walls."""
    from PIL import Image, ImageDraw
    P, h = rec.confident()
    rel = h - rec.floor
    m = (rel >= float(height_from)) & (rel <= float(height_to))
    if m.sum() < 40:
        raise ValueError(f"no confident geometry between {height_from} and {height_to} m "
                         f"above the floor")
    uv = rec.uv(P[m])

    allu = rec.uv(P)
    lo = np.percentile(allu, 1, axis=0) - 0.4
    hi = np.percentile(allu, 99, axis=0) + 0.4
    span = np.maximum(hi - lo, 1.0)
    Wpx = min(max(int(span[0] * px_per_m), 260), 1100)
    Hpx = min(max(int(span[1] * px_per_m), 260), 1100)
    sx, sy = Wpx / span[0], Hpx / span[1]

    img = np.full((Hpx, Wpx, 3), 252, np.uint8)
    xi = np.clip(((uv[:, 0] - lo[0]) * sx).astype(np.int32), 0, Wpx - 1)
    yi = np.clip((Hpx - 1 - (uv[:, 1] - lo[1]) * sy).astype(np.int32), 0, Hpx - 1)
    img[yi, xi] = _hex2rgb("#2a78d6")

    pad_l, pad_b, pad_t = 46, 40, 26
    canvas = Image.new("RGB", (Wpx + pad_l + 14, Hpx + pad_b + pad_t), "#fcfcfb")
    canvas.paste(Image.fromarray(img), (pad_l, pad_t))
    dr = ImageDraw.Draw(canvas)
    f = _font(12)
    for mm in range(int(np.floor(lo[0])), int(np.ceil(hi[0])) + 1):
        x = pad_l + (mm - lo[0]) * sx
        if pad_l <= x <= pad_l + Wpx:
            dr.line([(x, pad_t), (x, pad_t + Hpx)], fill="#e1e0d9")
            dr.text((x - 6, pad_t + Hpx + 6), f"{mm}", fill=_MUTED, font=f)
    for mm in range(int(np.floor(lo[1])), int(np.ceil(hi[1])) + 1):
        y = pad_t + Hpx - (mm - lo[1]) * sy
        if pad_t <= y <= pad_t + Hpx:
            dr.line([(pad_l, y), (pad_l + Wpx, y)], fill="#e1e0d9")
            dr.text((6, y - 7), f"{mm}", fill=_MUTED, font=f)
    dr.rectangle([pad_l, pad_t, pad_l + Wpx, pad_t + Hpx], outline="#c3c2b7")
    dr.text((pad_l, 6), f"slab {height_from:.2f}-{height_to:.2f} m above floor · 1 m grid",
            fill=_INK, font=f)
    # Measured on the slab's own points, not the whole cloud.
    meas = plan_measure(uv, window_lo=lo, window_hi=hi)
    info = {"height_band_m": [float(height_from), float(height_to)],
            "grid_spacing_m": 1.0, "points_in_band": int(m.sum()),
            "map_origin_m": [round(float(lo[0]), 2), round(float(lo[1]), 2)],
            "window_wd_m": [round(float(span[0]), 2), round(float(span[1]), 2)],
            **meas,
            "area_note": ("area_m2 and extent_m describe THIS SLAB only, not the room. A slab "
                          "just above the floor badly under-reads a room because furniture "
                          "occludes the floor: measured across this benchmark the 0-0.35 m slab "
                          "is ~0.57x the true floor area. For room size use birdseye_map's "
                          "area_m2, which spans floor to ceiling. This tool is for separating "
                          "what stands at a given height, not for measuring the room."),
            **rec.scale_check()}
    return _png(canvas), _plain(info)


def standpoint_view(rec: Recon, stand_at, face_towards, targets=None,
                    px_per_m: int = 46) -> tuple[bytes, dict]:
    """Top-down view re-oriented so the viewpoint is at the centre facing up, with measured target bearings."""
    from PIL import Image, ImageDraw
    # Arguments and outputs are room coordinates; the maths runs in the reconstruction's frame.
    S_room = [round(float(c), 2) for c in np.asarray(stand_at, np.float32)]
    S = rec.from_room(stand_at)
    T = rec.from_room(face_towards)
    fwd = T - S
    fwd = fwd - rec.up * float(fwd @ rec.up)            # onto the horizontal plane
    n = np.linalg.norm(fwd)
    if n < 1e-3:
        raise ValueError("stand_at and face_towards are the same place on the floor plan (x, y): stand at one "
                         "place and face another, e.g. stand at the door and face the sofa. To look down on the "
                         "room, use birdseye_map instead")
    fwd /= n
    # cross(fwd, up), not cross(up, fwd): in a right-handed frame the latter is the viewer's left.
    # See tests/test_standpoint_handedness.py.
    right = np.cross(fwd, rec.up); right /= np.linalg.norm(right)

    P, h = rec.confident()
    band = (h > rec.floor + 0.05) & (h < rec.ceiling - 0.05)
    P, h = P[band], h[band]
    rel = P - S
    xs = rel @ right                                     # +right
    ys = rel @ fwd                                       # +forward
    keep = (np.abs(xs) < 14) & (np.abs(ys) < 14)
    xs, ys, h = xs[keep], ys[keep], h[keep]

    R = float(max(3.0, np.percentile(np.hypot(xs, ys), 97)))
    size = min(max(int(2 * R * px_per_m), 320), 900)
    cx = cy = size // 2
    s = (size / 2 - 10) / R

    img = np.full((size, size, 3), 252, np.uint8)
    xi = np.clip((cx + xs * s).astype(np.int32), 0, size - 1)
    yi = np.clip((cy - ys * s).astype(np.int32), 0, size - 1)
    t = np.clip((h - rec.floor) / max(0.5, rec.ceiling - rec.floor), 0, 1)
    o = np.argsort(t)
    img[yi[o], xi[o]] = _ramp_rgb(t[o])

    pad_t, pad_b = 26, 44
    canvas = Image.new("RGB", (size, size + pad_t + pad_b), "#fcfcfb")
    canvas.paste(Image.fromarray(img), (0, pad_t))
    dr = ImageDraw.Draw(canvas)
    f = _font(12)
    C = (cx, cy + pad_t)

    for ang in (45, 135, 225, 315):
        a = np.deg2rad(ang)
        dr.line([C, (C[0] + np.sin(a) * size, C[1] - np.cos(a) * size)],
                fill="#c3c2b7", width=1)
    for m in range(1, int(R) + 1):
        r = m * s
        dr.ellipse([C[0] - r, C[1] - r, C[0] + r, C[1] + r], outline="#e1e0d9")
        dr.text((C[0] + 3, C[1] - r - 13), f"{m} m", fill=_MUTED, font=_font(11))
    for lbl, (dx, dy) in {"FRONT": (0, -1), "RIGHT": (1, 0),
                          "BACK": (0, 1), "LEFT": (-1, 0)}.items():
        tx = C[0] + dx * (size / 2 - 34) - dr.textlength(lbl, font=f) / 2
        ty = C[1] + dy * (size / 2 - 22) - 6
        dr.text((tx, ty), lbl, fill=_INK, font=f)

    dr.line([C, (C[0], C[1] - 26)], fill=_ACCENT, width=3)
    dr.polygon([(C[0], C[1] - 34), (C[0] - 5, C[1] - 24), (C[0] + 5, C[1] - 24)],
               fill=_ACCENT)
    dr.ellipse([C[0] - 5, C[1] - 5, C[0] + 5, C[1] + 5], fill=_ACCENT, outline="#fcfcfb")

    dr.text((10, 6), "you are at centre, facing FRONT · rings 1 m apart",
            fill=_INK, font=f)
    _legend(dr, 10, size + pad_t + 22, min(190, size - 120), 9,
            "floor", f"{rec.ceiling - rec.floor:.1f} m up", "colour = height above floor")
    bearings = []
    for i, w in enumerate(targets or []):
        q = rec.from_room(w) - S
        q = q - rec.up * float(q @ rec.up)
        fm, lm = float(q @ fwd), float(q @ right)
        deg = float(np.degrees(np.arctan2(lm, fm)))     # 0 = front, + = right, +-180 = back
        a = abs(deg)
        side = ("front" if a <= 45 else "back" if a >= 135 else
                ("right" if deg > 0 else "left"))
        bearings.append({
            "index": i, "world": [round(float(c), 2) for c in w],
            "forward_m": round(fm, 2), "lateral_m": round(lm, 2),
            "distance_m": round(float(np.hypot(fm, lm)), 2),
            "bearing_deg": round(deg, 1), "side": side,
            # Perpendicular distance to the nearest diagonal sector boundary; below ~0.3 m the side is within
            # reference-point noise.
            "margin_m": round(abs(float(np.hypot(fm, lm))) *
                              float(np.sin(np.radians(min(abs(a - 45), abs(a - 135))))), 2),
        })

    def _axis(d):
        return [round(float(d @ rec.e1), 3), round(float(d @ rec.e2), 3),
                round(float(d @ rec.up), 3)]

    info = {"stand_at": S_room,
            "facing": _axis(fwd),
            "right": _axis(right),
            "up": [0.0, 0.0, 1.0],
            "radius_m": round(R, 1), "metres_per_pixel": round(1.0 / s, 4),
            "targets": bearings,
            "note": "front is up; right/back/left follow clockwise. Quadrants are the "
                    "45-degree sectors marked by the grey lines. Pass targets=[[x,y,z],...] "
                    "to get each one's measured bearing and side instead of reading the "
                    "picture; margin_m below ~0.3 m means the side is not reliably decidable.",
            **rec.scale_check()}
    return _png(canvas), _plain(info)


def locate_in_frames(rec: Recon, world_xyz, k: int = 4,
                     radius_m: float = 0.25) -> tuple[list[dict], dict]:
    """Keyframes that see this room-frame point, and where in each."""
    W_room = np.asarray(world_xyz, np.float32)
    W = rec.from_room(W_room)
    N, H, Wd = rec.points.shape[:3]
    hits = []
    for i in range(N):
        d = np.linalg.norm(rec.points[i].astype(np.float32) - W, axis=-1)
        d[rec.conf[i] < CONF_MIN] = 1e9
        j = int(np.argmin(d))
        dm = float(d.flat[j])
        if dm <= radius_m:
            yy, xx = divmod(j, Wd)
            cam = rec.poses[i][:3, 3]
            hits.append({"timestamp": round(rec.frame_time(i), 2),
                         "u": round(xx / (Wd - 1), 4), "v": round(yy / (H - 1), 4),
                         "surface_offset_m": round(dm, 3),
                         "camera_distance_m": round(float(np.linalg.norm(cam - W)), 2)})
    hits.sort(key=lambda r: (r["surface_offset_m"], r["camera_distance_m"]))
    return _plain(hits[:k]), _plain({"world": [round(float(c), 2) for c in W_room],
                      "n_keyframes_seeing_it": len(hits),
                      "searched_keyframes": int(N), "radius_m": radius_m,
                      "note": ("u,v are normalised 0-1 image coordinates in the keyframe "
                               "at that timestamp; fetch it with get_frame"),
                      **rec.scale_check()})
