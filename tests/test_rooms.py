"""Room segmentation of the reconstruction's floor plan (svh/tools/rooms.py), on synthetic two-room scans."""
import numpy as np
import pytest

from svh.tools.geometry_e import Recon
from svh.tools.rooms import segment_rooms


def _scan(door_m=0.8, divider=True, path=((2, 2), (6, 2), (2, 2))):
    """Two 4 x 4 m rooms side by side (x 0-4 and 4.2-8.2), floor at z=0, walls 0-2.4 m, a dividing wall at
    x 4.0-4.2 with a doorway of `door_m` centred at y=2. The camera walks the path at 1.5 m."""
    rng = np.random.default_rng(0)
    pts = []
    xs, ys = np.arange(0.05, 8.2, 0.05), np.arange(0.05, 4.0, 0.05)
    X, Y = np.meshgrid(xs, ys)
    pts.append(np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1))                    # floor
    zs = np.arange(0.0, 2.4, 0.05)
    for z in zs:                                                                           # outer walls
        pts.append(np.stack([xs, np.zeros_like(xs), np.full_like(xs, z)], 1))
        pts.append(np.stack([xs, np.full_like(xs, 4.0), np.full_like(xs, z)], 1))
        pts.append(np.stack([np.zeros_like(ys), ys, np.full_like(ys, z)], 1))
        pts.append(np.stack([np.full_like(ys, 8.2), ys, np.full_like(ys, z)], 1))
        if divider:
            gap = np.abs(ys - 2.0) <= door_m / 2
            for x in (4.0, 4.1, 4.2):
                yy = ys[~gap] if z < 2.05 else ys                                          # lintel above the door
                pts.append(np.stack([np.full_like(yy, x), yy, np.full_like(yy, z)], 1))
    P = np.concatenate(pts).astype(np.float32)
    P += rng.normal(0, 0.005, P.shape).astype(np.float32)
    cams = np.concatenate([np.linspace(a, b, 15) for a, b in zip(path[:-1], path[1:])])
    n = len(cams)
    per = int(np.ceil(len(P) / n))
    P = np.concatenate([P, np.repeat(P[-1:], per * n - len(P), 0)]).reshape(n, 1, per, 3)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], n, 0)
    poses[:, 0, 3], poses[:, 1, 3], poses[:, 2, 3] = cams[:, 0], cams[:, 1], 1.5
    return Recon(points=P.astype(np.float16), conf=np.full(P.shape[:3], 255, np.uint8), poses=poses,
                 up=np.array([0, 0, 1], np.float32), e1=np.array([1, 0, 0], np.float32),
                 e2=np.array([0, 1, 0], np.float32), timestamps=np.arange(n, dtype=np.float32),
                 meta={"floor": 0.0, "ceiling": 2.4, "cam_height": 1.5, "align_deg": 0.0})


def test_a_doorway_splits_two_rooms_named_by_first_visit():
    rm = segment_rooms(_scan(), step=1)
    assert rm.n == 2
    assert rm.room_of([2, 2, 0.5]) == "R1"           # the camera starts here
    assert rm.room_of([6, 2, 0.5]) == "R2"


def test_visits_follow_the_camera_out_and_back():
    rm = segment_rooms(_scan(), step=1)
    assert [v[0] for v in rm.visits] == ["R1", "R2", "R1"]
    assert rm.visits[0][1] == 0.0 and rm.visits[-1][2] == float(len(rm.cam_room) - 1)


def test_no_divider_is_one_room():
    rm = segment_rooms(_scan(divider=False), step=1)
    assert rm.n == 1 and rm.room_of([6, 2, 0.5]) == "R1"


def test_a_wide_opening_is_one_open_space():
    rm = segment_rooms(_scan(door_m=2.4), step=1)
    assert rm.n == 1


def test_a_point_on_a_wall_gets_the_nearest_room_and_far_away_gets_none():
    rm = segment_rooms(_scan(), step=1)
    assert rm.room_of([0.02, 2.0, 1.5]) == "R1"      # a picture on the outer wall of R1
    assert rm.room_of([30.0, 30.0, 0.0]) is None


def test_summary_lists_each_room_with_its_camera_times():
    rm = segment_rooms(_scan(), step=1)
    s = rm.summary()
    assert [r["room"] for r in s] == ["R1", "R2"]
    assert len(s[0]["camera_in_room_s"]) == 2 and len(s[1]["camera_in_room_s"]) == 1
    assert all(len(span) == 2 and span[0] <= span[1] for r in s for span in r["camera_in_room_s"])
