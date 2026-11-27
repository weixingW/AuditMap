"""Every coordinate an agent sees or passes is in ONE room frame: x, y on the floor, z = height above it.

The room frame (e1, e2, up) is right-handed with the floor at z = 0; x, y are the axes birdseye_map grids in.
The orientation oracle is the point grid: adjacent columns give image-right, adjacent rows image-down.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from svh.tools.geometry_e import (CONF_MIN, Recon, birdseye_map, locate_in_frames, scaled_frame,
                                  standpoint_view)
from vsi_data import NO_RECONS, cached_recons

RECON = cached_recons()
pytestmark = pytest.mark.skipif(not RECON, reason=NO_RECONS)
SAMPLE = RECON[:: max(1, len(RECON) // 6)][:6]


def _dir_room(rec: Recon, d: np.ndarray) -> np.ndarray:
    """A world DIRECTION in room axes (no floor offset)."""
    return np.array([d @ rec.e1, d @ rec.e2, d @ rec.up], float)


def _view_basis(rec: Recon, k: int):
    """(image-right, forward) of keyframe k in world coordinates, from the point grid."""
    A = np.asarray(rec.points[k], float)
    R = np.nanmean(np.diff(A, axis=1), axis=(0, 1))
    D = np.nanmean(np.diff(A, axis=0), axis=(0, 1))
    return R, np.cross(R, D)


def _confident_pixel(rec: Recon):
    """(keyframe, u, v) of a pixel above the tools' confidence floor."""
    k = int(np.argmax((rec.conf >= CONF_MIN).reshape(len(rec.conf), -1).sum(1)))
    js, is_ = np.nonzero(rec.conf[k] >= CONF_MIN)
    m = len(js) // 2
    H, W = rec.conf.shape[1:]
    return k, is_[m] / (W - 1), js[m] / (H - 1)


@pytest.mark.parametrize("path", SAMPLE, ids=lambda p: Path(p).stem)
def test_room_frame_round_trips_and_z_is_height(path: str) -> None:
    rec = Recon.load(path)
    P, h = rec.confident()
    P, h = P[::997], h[::997]
    Q = rec.to_room(P)
    assert np.allclose(rec.from_room(Q), P, atol=2e-3)
    assert np.allclose(Q[:, 2], h - rec.floor, atol=2e-3), "room z must be height above the floor"
    # the same axes birdseye_map grids in
    assert np.allclose(Q[:, :2], rec.uv(P), atol=2e-3)


@pytest.mark.parametrize("path", SAMPLE, ids=lambda p: Path(p).stem)
def test_room_xy_is_an_unmirrored_floor_plan(path: str) -> None:
    """Looking down with z up, the viewer's right must be CLOCKWISE from where they face."""
    rec = Recon.load(path)
    k = len(rec.points) // 2
    R, F = _view_basis(rec, k)
    r, f = _dir_room(rec, R)[:2], _dir_room(rec, F)[:2]
    r, f = r / np.linalg.norm(r), f / np.linalg.norm(f)
    cross_z = float(f[0] * r[1] - f[1] * r[0])
    assert cross_z < -0.8, f"right should be clockwise of forward in room x-y, got {cross_z:.3f}"


@pytest.mark.parametrize("path", SAMPLE, ids=lambda p: Path(p).stem)
def test_standpoint_view_takes_room_coordinates(path: str) -> None:
    """A target placed to the camera's image-right, in room coordinates, is reported on the right --
    and plain 2-D arithmetic on the same room numbers agrees with the tool."""
    rec = Recon.load(path)
    k = len(rec.points) // 2
    R, F = _view_basis(rec, k)
    cam = rec.to_room(rec.poses[k][:3, 3])
    f = _dir_room(rec, F); f[2] = 0; f /= np.linalg.norm(f)
    r = _dir_room(rec, R); r[2] = 0; r /= np.linalg.norm(r)
    stand, face, target = cam, cam + 2.0 * f, cam + 2.0 * f + 1.5 * r
    _, info = standpoint_view(rec, stand.tolist(), face.tolist(), targets=[target.tolist()])
    t = info["targets"][0]
    assert t["side"] == "front" and t["lateral_m"] > 1.0, t
    _, info = standpoint_view(rec, stand.tolist(), face.tolist(), targets=[(cam + 2.0 * r).tolist()])
    t = info["targets"][0]
    assert t["side"] == "right", t
    # the agent's own arithmetic in room x-y: lateral = cross_z(target - stand, forward)
    d = (cam + 2.0 * r - stand)[:2]
    lateral = float(d[0] * f[1] - d[1] * f[0])
    assert lateral > 0 and abs(lateral - t["lateral_m"]) < 0.05
    assert info["up"] == [0.0, 0.0, 1.0]
    assert info["stand_at"] == [round(float(c), 2) for c in stand]


@pytest.mark.parametrize("path", SAMPLE[:3], ids=lambda p: Path(p).stem)
def test_locate_in_frames_and_birdseye_marks_take_room_coordinates(path: str) -> None:
    rec = Recon.load(path)
    k, u, v = _confident_pixel(rec)
    w, c = rec.pixel_to_world(k, u, v)
    room = rec.to_room(w).tolist()
    hits, info = locate_in_frames(rec, room, k=50)
    assert info["world"] == [round(float(x), 2) for x in room]
    assert any(abs(hh["timestamp"] - round(rec.frame_time(k), 2)) < 1e-6 for hh in hits), \
        "the keyframe the point was taken from must see it"
    _, binfo = birdseye_map(rec, mark=[room])
    assert binfo["marks"][0]["world"] == [round(float(x), 2) for x in room]


def test_tool_notes_survive_the_scale_check() -> None:
    rec = Recon.load(RECON[0])
    k = len(rec.points) // 2
    cam = rec.to_room(rec.poses[k][:3, 3])
    _, info = standpoint_view(rec, cam.tolist(), (cam + [1.0, 0.0, 0.0]).tolist())
    assert info["note"].startswith("front is up"), info["note"]
    assert "scale_note" in info and "scale_plausible" in info
    _, info = locate_in_frames(rec, cam.tolist())
    assert info["note"].startswith("u,v are normalised"), info["note"]
    rgb = np.zeros(rec.conf.shape[1:] + (3,), np.uint8)
    _, info = scaled_frame(rec, rgb, rec.frame_time(k))
    assert info["note"].startswith("read a distance"), info["note"]
