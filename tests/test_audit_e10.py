"""Audit coverage of every measurement and reasoning step (not used by the released configurations).
bind_coords: points passed to standpoint_view / locate_in_frames must be verified positions.
derive_answer: rel_direction / rel_distance answers are derived from verified evidence; a contradicting answer is
refused once, and rel_distance needs every candidate verified."""
import io

from PIL import Image

from svh.audit.session import AuditSession


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


KF = [round(x * 1.5, 2) for x in range(0, 67)]


class Reloc:
    """Finds whatever was clicked: a small box around the click."""
    def __init__(self):
        self.last = (0.5, 0.5)

    def locate(self, jpeg, name):
        u, v = self.last
        return {"ok": True, "boxes": [[u - 0.05, v - 0.05, u + 0.05, v + 0.05]], "raw": ""}

    def pick_tile(self, png, name, n):
        return None


def _s(tmp_path, question, qtype, options, **kw):
    (tmp_path / "reasoning").mkdir(parents=True)
    R = Reloc()
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), R,
                     pixel_to_room=lambda t, u, v: ([round(u * 10, 3), round(v * 10, 3), 0.5], True),
                     frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, act="force", nv_search=True,
                     keyframe_times=lambda: KF, question=question, no_carry=True, remember=True, map_all=True,
                     rollback=True, nv_rings=True, closest_point=True, question_type=qtype,
                     box_points=lambda t, b: [[round((b[0] + b[2]) / 2 * 10, 3), round((b[1] + b[3]) / 2 * 10, 3), 0.5]],
                     options=options, **kw)
    S._R = R
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 99.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    return S


def _click(S, name, xy, t=10.0):
    u, v = xy[0] / 10, xy[1] / 10
    S._R.last = (u, v)
    args = {"timestamp": t, "u": u, "v": v, "target": name}
    assert S.gate("point_to_3d", args) is None
    S.record("point_to_3d", args, {"world": [xy[0], xy[1], 0.5], "usable": True, "timestamp_used": t}, [])


DIR_Q = "If I am standing by the chair and facing the door, is the table to my left or right?"
DIR_OPTS = ["A. left", "B. right"]
DIST_Q = "Which of these (chair, table, lamp, desk) is closest to the sofa, measuring from their nearest points?"
DIST_OPTS = ["A. chair", "B. table", "C. lamp", "D. desk"]


# ------------------------------------------------------------------ bind_coords
def test_a1_refuses_an_unverified_coordinate_twice_then_lets_it_through(tmp_path):
    S = _s(tmp_path, DIR_Q, "object_rel_direction", DIR_OPTS, bind_coords=True)
    _click(S, "chair", (1.0, 1.0))
    args = {"stand_at": [1.0, 1.0, 0.5], "face_towards": [3.0, 3.0, 0.5]}
    m1 = S.gate("standpoint_view", args)
    assert m1 and m1.startswith("REFUSED") and "face_towards" in m1 and "chair" in m1
    assert S.gate("standpoint_view", args)
    assert S.gate("standpoint_view", args) is None                      # after two refusals it is waived


def test_a1_passes_verified_coordinates_and_checks_locate_in_frames(tmp_path):
    S = _s(tmp_path, DIR_Q, "object_rel_direction", DIR_OPTS, bind_coords=True)
    _click(S, "chair", (1.0, 1.0))
    _click(S, "door", (1.0, 4.0))
    assert S.gate("standpoint_view", {"stand_at": [1.2, 1.1, 0.4], "face_towards": [1.0, 4.0, 0.5],
                                      "targets": [[1.0, 1.0, 0.5]]}) is None
    assert S.gate("locate_in_frames", {"world_xyz": [6.0, 6.0, 0.5]})


def test_a1_off_lets_anything_through(tmp_path):
    S = _s(tmp_path, DIR_Q, "object_rel_direction", DIR_OPTS)
    assert S.gate("standpoint_view", {"stand_at": [9.0, 9.0, 0.5], "face_towards": [3.0, 3.0, 0.5]}) is None


# ------------------------------------------------------------------ derive_answer: rel_direction
def test_a2_refuses_a_direction_that_contradicts_the_verified_points_once(tmp_path):
    S = _s(tmp_path, DIR_Q, "object_rel_direction", DIR_OPTS, derive_answer=True)
    _click(S, "chair", (1.0, 1.0))
    _click(S, "door", (1.0, 4.0))          # facing +y, so +x is to the right
    _click(S, "table", (2.0, 2.0))
    r = S.submit_answer("A")
    assert not r["ok"] and "right" in r["refused"]
    assert S.submit_answer("A")["ok"]                                    # once only


def test_a2_accepts_a_direction_that_agrees(tmp_path):
    S = _s(tmp_path, DIR_Q, "object_rel_direction", DIR_OPTS, derive_answer=True)
    for n, xy in (("chair", (1.0, 1.0)), ("door", (1.0, 4.0)), ("table", (2.0, 2.0))):
        _click(S, n, xy)
    assert S.submit_answer("B")["ok"]


def test_a2_stays_silent_near_a_decision_boundary(tmp_path):
    S = _s(tmp_path, DIR_Q, "object_rel_direction", DIR_OPTS, derive_answer=True)
    for n, xy in (("chair", (1.0, 1.0)), ("door", (1.0, 4.0)), ("table", (1.1, 3.0))):   # ~3 deg right
        _click(S, n, xy)
    assert S.submit_answer("A")["ok"]


# ------------------------------------------------------------------ derive_answer: rel_distance
def test_a3_asks_for_every_candidate_before_ranking(tmp_path):
    S = _s(tmp_path, DIST_Q, "object_rel_distance", DIST_OPTS, derive_answer=True)
    _click(S, "sofa", (5.0, 5.0))
    _click(S, "chair", (5.0, 6.0))
    r = S.submit_answer("A")
    assert not r["ok"] and "table" in r["refused"] and "lamp" in r["refused"] and "desk" in r["refused"]


def test_a2_refuses_a_ranking_that_contradicts_the_closest_points(tmp_path):
    S = _s(tmp_path, DIST_Q, "object_rel_distance", DIST_OPTS, derive_answer=True)
    for n, xy in (("sofa", (5.0, 5.0)), ("chair", (5.0, 6.0)), ("table", (5.0, 8.0)), ("lamp", (8.0, 5.0)),
                  ("desk", (1.0, 1.0))):
        _click(S, n, xy)
    r = S.submit_answer("B")
    assert not r["ok"] and "chair" in r["refused"]
    assert S.submit_answer("B")["ok"]


def test_a2_accepts_the_closest_candidate(tmp_path):
    S = _s(tmp_path, DIST_Q, "object_rel_distance", DIST_OPTS, derive_answer=True)
    for n, xy in (("sofa", (5.0, 5.0)), ("chair", (5.0, 6.0)), ("table", (5.0, 8.0)), ("lamp", (8.0, 5.0)),
                  ("desk", (1.0, 1.0))):
        _click(S, n, xy)
    assert S.submit_answer("A")["ok"]


def test_a2_off_accepts_anything(tmp_path):
    S = _s(tmp_path, DIST_Q, "object_rel_distance", DIST_OPTS)
    _click(S, "sofa", (5.0, 5.0))
    assert S.submit_answer("D")["ok"]


def test_harness_forwards_the_e10_switches_and_the_options(monkeypatch, tmp_path, fake_recon):
    from types import SimpleNamespace
    from svh.harnesses import base as B
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_BIND": "1", "SVH_AUDIT_DERIVE": "1"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3.8-27b",
                         condition_id="x", out_dir=tmp_path,
                         cfg={"geometry": {"recon_root": fake_recon("arkitscenes/41069025")}, "cogmap": {"enabled": True}})
    item = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="q", options=["A. left", "B. right"],
                           question_type="object_rel_direction")
    env = B.mcp_config_json(item.video_key, ac, item)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_BIND"] == "1" and env["SVH_AUDIT_DERIVE"] == "1"
    import json
    assert json.loads(env["SVH_QUESTION_OPTIONS"]) == ["A. left", "B. right"]
