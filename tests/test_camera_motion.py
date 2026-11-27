"""camera_motion / view_relations / birdseye camera markers (SVH_CAMERA_TOOLS=1, for multi-view stills)."""
import numpy as np
import pytest

from svh.audit.session import CAMERA_LOOKS, LOOK_TOOLS
from svh.prompt import PROMPT_ADDENDA
from svh.tools.geometry_e import Recon, birdseye_map, camera_motion


def _pose(pos, fwd):
    """OpenCV camera-to-world with forward (+z) = fwd, up = +z world, so camera y points down."""
    f = np.asarray(fwd, np.float32); f /= np.linalg.norm(f)
    down = np.array([0, 0, -1], np.float32)
    x = np.cross(down, f); x /= np.linalg.norm(x)            # camera right
    y = np.cross(f, x)
    T = np.eye(4, dtype=np.float32); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, f, pos
    return T


@pytest.fixture
def rec():
    g = np.mgrid[-2:2:0.5, -2:2:0.5].reshape(2, -1).T
    P = np.concatenate([np.c_[g, np.full(len(g), z)] for z in (0.0, 0.5, 1.0, 2.0, 2.5)]).astype(np.float32)
    pts = np.stack([P.reshape(1, -1, 3)] * 2)                    # N=2, H=1, W=k
    poses = np.stack([_pose([0, 0, 1.5], [0, 1, 0]), _pose([-1, 0.5, 1.5], [-1, 0, 0])])
    return Recon(points=pts.astype(np.float16), conf=np.full(pts.shape[:3], 255, np.uint8), poses=poses,
                 up=np.array([0, 0, 1], np.float32), e1=np.array([1, 0, 0], np.float32),
                 e2=np.array([0, 1, 0], np.float32), timestamps=np.array([0.0, 1.0], np.float32),
                 meta={"floor": 0.0, "ceiling": 2.5, "cam_height": 1.5, "align_deg": 0.0})


def test_camera_motion_is_in_the_first_views_frame(rec):
    m = camera_motion(rec, 0.0, 1.0)
    assert m["forward_m"] == pytest.approx(0.5, abs=0.01)
    assert m["right_m"] == pytest.approx(-1.0, abs=0.01)          # moved LEFT
    assert m["turn_right_deg"] == pytest.approx(-90, abs=1)        # turned LEFT
    assert "left" in m["summary"].lower() and "forward" in m["summary"].lower()
    back = camera_motion(rec, 1.0, 0.0)
    assert back["turn_right_deg"] == pytest.approx(90, abs=1)


def test_birdseye_reports_each_view_with_its_heading(rec):
    assert "cameras" not in birdseye_map(rec)[1]          # off by default
    png, info = birdseye_map(rec, cameras=True)
    assert png.startswith(b"\x89PNG")
    cams = info["cameras"]
    assert [c["t"] for c in cams] == [0.0, 1.0]
    assert cams[0]["xy"] == pytest.approx([0, 0], abs=0.01) and cams[0]["heading_deg"] == pytest.approx(0, abs=1)
    assert cams[1]["heading_deg"] == pytest.approx(270, abs=1)      # facing -x = west


def test_camera_tools_are_looks_only_when_switched_on():
    assert not ({"camera_motion", "birdseye_map"} & LOOK_TOOLS)    # default protocol unchanged
    assert CAMERA_LOOKS == {"camera_motion", "birdseye_map", "view_relations"}


def test_views_addendum_explains_stills_and_names_the_tool():
    t = PROMPT_ADDENDA["views"]
    assert "camera_motion" in t and "image" in t and "view_relations" in t


def _ring():
    """Four cameras around an object at the origin: front (south, facing north), left (west, facing east),
    back (north, facing south), right (east, facing west) -- MindCube 'among' layout."""
    poses = np.stack([_pose([0, -2, 1.5], [0, 1, 0]), _pose([-2, 0, 1.5], [1, 0, 0]),
                      _pose([0, 2, 1.5], [0, -1, 0]), _pose([2, 0, 1.5], [-1, 0, 0])])
    g = np.mgrid[-3:3:0.5, -3:3:0.5].reshape(2, -1).T
    P = np.concatenate([np.c_[g, np.full(len(g), z)] for z in (0.0, 1.0, 2.5)]).astype(np.float32)
    pts = np.stack([P.reshape(1, -1, 3)] * 4)
    return Recon(points=pts.astype(np.float16), conf=np.full(pts.shape[:3], 255, np.uint8), poses=poses,
                 up=np.array([0, 0, 1], np.float32), e1=np.array([1, 0, 0], np.float32),
                 e2=np.array([0, 1, 0], np.float32), timestamps=np.array([0.0, 1.0, 2.0, 3.0], np.float32),
                 meta={"floor": 0.0, "ceiling": 2.5, "cam_height": 1.5, "align_deg": 0.0})


def test_view_relations_say_which_image_looks_toward_your_left():
    from svh.tools.geometry_e import view_relations
    rel = {r["t"]: r for r in view_relations(_ring(), 0.0)["views"]}   # standing at image 1 (front)
    assert rel[3.0]["looks_toward"] == "your LEFT"       # the right-hand camera faces west = image 1's left
    assert rel[1.0]["looks_toward"] == "your RIGHT"      # the left-hand camera faces east
    assert rel[2.0]["looks_toward"] == "back at you"     # the back camera faces south, toward image 1
    assert "left" in rel[3.0]["meaning"].lower()
