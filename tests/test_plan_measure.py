"""Every plan-rendering tool must return a number, not just a picture.

The synthetic tests pin the geometry; the cached-reconstruction tests pin the contract.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from svh.tools.geometry_e import Recon, birdseye_map, elevation_slice, plan_measure, standpoint_view
from vsi_data import NO_RECONS, cached_recons

RECON = cached_recons()


def test_area_of_a_known_rectangle() -> None:
    """A filled 4 x 3 m rectangle must measure ~12 m2 both ways."""
    rng = np.random.default_rng(0)
    uv = np.column_stack([rng.uniform(0, 4, 40_000), rng.uniform(0, 3, 40_000)])
    m = plan_measure(uv)
    assert 11.0 <= m["rect_area_m2"] <= 12.2, m["rect_area_m2"]
    assert 10.5 <= m["occupied_area_m2"] <= 12.5, m["occupied_area_m2"]
    assert m["area_m2"] == m["rect_area_m2"], "area_m2 must be the rectangle; see plan_measure"
    assert abs(m["extent_m"][0] - 4.0) < 0.2 and abs(m["extent_m"][1] - 3.0) < 0.2


def test_occupancy_is_smaller_than_the_rectangle_for_an_L_shape() -> None:
    """On a non-convex plan the two numbers must differ."""
    rng = np.random.default_rng(1)
    arm_a = np.column_stack([rng.uniform(0, 4, 30_000), rng.uniform(0, 1, 30_000)])
    arm_b = np.column_stack([rng.uniform(0, 1, 30_000), rng.uniform(0, 3, 30_000)])
    m = plan_measure(np.vstack([arm_a, arm_b]))
    assert m["occupied_area_m2"] < 0.75 * m["rect_area_m2"], (
        f"L-shape: occupancy {m['occupied_area_m2']} vs rect {m['rect_area_m2']}")


def test_clipped_fraction_reports_geometry_outside_the_window() -> None:
    rng = np.random.default_rng(2)
    uv = np.column_stack([rng.uniform(0, 10, 20_000), rng.uniform(0, 10, 20_000)])
    inside = plan_measure(uv, window_lo=[0, 0], window_hi=[10, 10])
    assert inside["clipped_fraction"] == 0.0
    half = plan_measure(uv, window_lo=[0, 0], window_hi=[5, 10])
    assert 0.4 < half["clipped_fraction"] < 0.6, half["clipped_fraction"]


def test_empty_input_does_not_raise() -> None:
    m = plan_measure(np.empty((0, 2)))
    assert m["area_m2"] == 0.0 and m["occupied_area_m2"] == 0.0


@pytest.mark.skipif(not RECON, reason=NO_RECONS)
def test_renderers_return_an_area_and_it_is_json_safe() -> None:
    rec = Recon.load(RECON[0])
    for png, info in (birdseye_map(rec), elevation_slice(rec, 0.4, 1.0)):
        assert png[:4] == b"\x89PNG"
        for key in ("area_m2", "rect_area_m2", "extent_m", "clipped_fraction"):
            assert key in info, f"{key} missing from the info dict"
        assert info["area_m2"] > 0
        assert len(info["extent_m"]) == 2
        # The MCP layer json.dumps() this, and numpy scalars are not serialisable.
        json.dumps(info)
        assert "area_note" in info, "the tool must say which number to prefer"
    # the padded plot window must not be reported as the room's footprint
    _, bi = birdseye_map(rec)
    assert "footprint_wd_m" not in bi
    assert "window_wd_m" in bi, "the window is still worth reporting, under an honest name"


@pytest.mark.skipif(not RECON, reason=NO_RECONS)
def test_standpoint_view_measures_targets() -> None:
    """A target placed to the viewer's right must be reported as `right`, with a bearing."""
    rec = Recon.load(RECON[0])
    up = np.asarray(rec.up, float)
    up /= np.linalg.norm(up)
    k = len(rec.poses) // 2
    S = rec.poses[k][:3, 3].astype(float)
    fwd = rec.poses[k][:3, 2].astype(float)
    fwd = fwd - up * (fwd @ up)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)

    # standpoint_view speaks ROOM coordinates (Recon.to_room); S, fwd, right are world-frame here.
    R = lambda P: rec.to_room(P).tolist()                                  # noqa: E731
    _, info = standpoint_view(rec, stand_at=R(S),
                              face_towards=R(S + fwd),
                              targets=[R(S + right * 2.0),
                                       R(S + fwd * 2.0),
                                       R(S - right * 2.0)])
    t = info["targets"]
    assert len(t) == 3
    assert t[0]["side"] == "right", t[0]
    assert t[1]["side"] == "front", t[1]
    assert t[2]["side"] == "left", t[2]
    assert t[0]["lateral_m"] > 0 and t[2]["lateral_m"] < 0
    assert abs(t[1]["bearing_deg"]) < 10, t[1]["bearing_deg"]
    assert "up" in info and "right" in info, "the gravity frame must be exposed"
    json.dumps(info)
