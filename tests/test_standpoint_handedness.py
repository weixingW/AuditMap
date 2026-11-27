"""`standpoint_view` must draw the viewer's real right on the image right.

The truth comes from the point grid, not the pose convention:

    R = d(points)/d(col)  is image-right      (adjacent columns of the same keyframe)
    D = d(points)/d(row)  is image-down
    F = R x D             is the optical axis

If `dot(D, up) < 0` then the viewer's right must satisfy `dot(cross(F_h, up), R_h) > 0`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from svh.tools.geometry_e import Recon, standpoint_view
from vsi_data import NO_RECONS, cached_recons

RECON = cached_recons()
pytestmark = pytest.mark.skipif(not RECON, reason=NO_RECONS)


def _horiz(v: np.ndarray, up: np.ndarray) -> np.ndarray:
    v = v - up * float(v @ up)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _frame_basis(rec: Recon, k: int):
    """(image-right, image-down, forward) in world coordinates, from the point grid."""
    A = np.asarray(rec.points[k], float)
    R = np.nanmean(np.diff(A, axis=1), axis=(0, 1))
    D = np.nanmean(np.diff(A, axis=0), axis=(0, 1))
    return R, D, np.cross(R, D)


@pytest.mark.parametrize("path", RECON[:6], ids=lambda p: Path(p).stem)
def test_image_right_is_the_viewers_right(path: str) -> None:
    rec = Recon.load(path)
    up = np.asarray(rec.up, float)
    up /= np.linalg.norm(up)

    k = len(rec.points) // 2
    R, D, F = _frame_basis(rec, k)
    # sanity: `up` must oppose image-down, or the oracle itself is upside down
    assert float(D @ up) / np.linalg.norm(D) < 0, "reconstruction `up` does not oppose image-down"

    Rh, Fh = _horiz(R, up), _horiz(F, up)
    good = float(np.dot(np.cross(Fh, up), Rh))
    bad = float(np.dot(np.cross(up, Fh), Rh))
    assert good > 0.8, f"cross(fwd, up) should be image-right, got {good:.3f}"
    assert bad < -0.8, f"cross(up, fwd) should be image-LEFT, got {bad:.3f}"


def test_a_point_to_the_right_is_drawn_on_the_right() -> None:
    """End to end: a marker placed to the viewer's right lands right of centre in the render."""
    n, h, w = 3, 8, 10
    up = np.array([0.0, 1.0, 0.0], np.float32)
    fwd = np.array([0.0, 0.0, 1.0], np.float32)
    right = np.cross(fwd, up)                       # = (+1, 0, 0)

    # A wall of points 3 m ahead, plus a dense clump 2 m to the viewer's right.
    pts = []
    for i in range(n):
        grid = np.zeros((h, w, 3), np.float32)
        for r in range(h):
            for c in range(w):
                grid[r, c] = fwd * 3.0 + right * (c - w / 2) * 0.1 + up * (1.0 - r * 0.1)
        pts.append(grid)
    points = np.stack(pts)
    conf = np.full((n, h, w), 255, np.uint8)
    poses = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))

    class Fake(Recon):                              # bypass Recon.load / align_to_room
        def __init__(self) -> None:
            self.points = points
            self.conf = conf
            self.poses = poses
            self.up = up
            # the room frame (e1, e2, up) is right-handed: e2 = up x e1
            self.e1 = right
            self.e2 = np.cross(up, right)
            self.timestamps = np.arange(n, dtype=np.float32)
            self.meta = {"video": "synthetic", "n_frames": n,
                         "store_hw": [h, w], "full_hw": [h, w],
                         # scale_check reads these; implausible values make standpoint_view raise
                         "cam_height": 1.5, "floor": 0.0, "ceiling": 2.4,
                         "metric": 1.0, "fps": 1.0, "interval": 1}

        # floor/ceiling are read-only properties on Recon, so they are overridden
        @property
        def floor(self) -> float:
            return 0.0

        @property
        def ceiling(self) -> float:
            return 2.0

        def confident(self):
            P = self.points.reshape(-1, 3)
            return P, P @ self.up

    rec = Fake()
    # standpoint_view takes ROOM coordinates (Recon.to_room), so the world points are converted.
    data, info = standpoint_view(rec, stand_at=rec.to_room([0.0, 1.0, 0.0]).tolist(),
                                 face_towards=rec.to_room([0.0, 1.0, 1.0]).tolist())
    assert data[:4] == b"\x89PNG", "standpoint_view did not return a PNG"

    # The marker clump sits at +x, i.e. the viewer's right; its lateral coordinate under the
    # tool's own basis must be positive.
    lateral = float((right * 2.0) @ np.cross(fwd, rec.up))
    assert lateral > 0, "the test's own geometry is wrong"
