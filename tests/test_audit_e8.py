"""Closest-point audit for abs_distance (SVH_AUDIT_CLOSEST): with both objects verified, the auditor states the
closest-point distance and refuses once an answer more than 30% off."""
import io
import json

import numpy as np
from PIL import Image

from svh.audit.session import AuditSession
from vsi_data import needs_scene


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


SOFA_BOX = [0.1, 0.1, 0.4, 0.5]
CHAIR_BOX = [0.6, 0.1, 0.9, 0.5]


class Reloc:
    def __init__(self, replies):
        self.replies = list(replies)

    def locate(self, jpeg, name):
        return self.replies.pop(0)

    def pick_tile(self, png, name, n):
        return None


def _points(t, box, exclude=None):
    """Two boxes of points 1.0 m apart at their closest faces: the sofa spans x 0..1, the chair x 2..3."""
    x0 = 0.0 if box == SOFA_BOX else 2.0
    g = np.linspace(0, 1, 21)          # dense enough that the robust closest distance (10th point) is the face
    return np.array([[x0 + a, b, 0.5] for a in g for b in g])


def _s(tmp_path, qtype="object_abs_distance", closest=True,
       question="How many meters separate the closest points of the sofa and the chair?"):
    (tmp_path / "reasoning").mkdir(parents=True)
    replies = [{"ok": True, "boxes": [SOFA_BOX], "raw": ""}, {"ok": True, "boxes": [CHAIR_BOX], "raw": ""}]
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), Reloc(replies),
                     pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                     frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, act="force",
                     nv_search=True, keyframe_times=lambda: [0.0, 1.0, 2.0], question=question, no_carry=True,
                     remember=True, map_all=True, rollback=True, nv_rings=True,
                     closest_point=closest, question_type=qtype, box_points=_points)
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 30.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    return S


def _click(S, target, u, v, t=5.0):
    args = {"timestamp": t, "u": u, "v": v, "target": target}
    assert S.gate("point_to_3d", args) is None
    return S.record("point_to_3d", args, {"world": [round(u * 4, 3), round(v * 4, 3), 0.5], "usable": True,
                                          "timestamp_used": t}, [])


def _verify_both(S):
    _click(S, "sofa", 0.25, 0.3)
    _click(S, "chair", 0.75, 0.3)
    return "\n".join(S.pop_feedback())


def test_both_objects_verified_gives_the_closest_point_distance(tmp_path):
    S = _s(tmp_path)
    fb = _verify_both(S)
    assert "CLOSEST POINTS" in fb and "1.00 m" in fb and "2.00 m" in fb   # clicks are 2.00 m apart
    rows = [json.loads(x) for x in S.ledger.path.read_text().splitlines()]
    cp = [r for r in rows if r.get("kind") == "closest_point"]
    assert len(cp) == 1 and abs(cp[0]["distance"] - 1.0) < 1e-6


def test_an_answer_far_from_the_closest_points_is_refused_once(tmp_path):
    S = _s(tmp_path)
    _verify_both(S)
    r1 = S.submit_answer("2.0")
    assert not r1["ok"] and "1.00 m" in r1["refused"] and "closest points" in r1["refused"]
    r2 = S.submit_answer("2.0")
    assert r2["ok"]


def test_an_answer_near_the_closest_points_is_accepted(tmp_path):
    S = _s(tmp_path)
    _verify_both(S)
    assert S.submit_answer("1.1")["ok"]


def test_other_question_types_are_not_checked(tmp_path):
    S = _s(tmp_path, qtype="object_rel_distance",
           question="Which of these (sofa, chair, lamp, tv) is closest to the door?")
    assert "CLOSEST POINTS" not in _verify_both(S)
    assert S.submit_answer("A")["ok"]


def test_without_the_flag_e7_is_unchanged(tmp_path):
    S = _s(tmp_path, closest=False)
    assert "CLOSEST POINTS" not in _verify_both(S)
    assert S.submit_answer("2.0")["ok"]


def test_harness_forwards_the_question_type_and_the_switch(monkeypatch, tmp_path, fake_recon):
    from types import SimpleNamespace
    from svh.harnesses import base as B
    for k, v in {"SVH_AUDIT": "1", "SVH_PROMPT_VARIANT": "E3", "SVH_AUDIT_CLOSEST": "1"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3.8-27b",
                         condition_id="x", out_dir=tmp_path,
                         cfg={"geometry": {"recon_root": fake_recon("arkitscenes/41069025")}, "cogmap": {"enabled": True}})
    item = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How far is the chair from the sofa?",
                           options=None, question_type="object_abs_distance")
    env = B.mcp_config_json(item.video_key, ac, item)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_CLOSEST"] == "1" and env["SVH_QUESTION_TYPE"] == "object_abs_distance"


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@needs_scene()
def test_server_box_points_come_from_the_reconstruction(tmp_path, monkeypatch):
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_ACT": "force",
                 "SVH_AUDIT_NO_CARRY": "1", "SVH_AUDIT_CLOSEST": "1", "SVH_QUESTION_TYPE": "object_abs_distance"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: Reloc([]))
    seen = {}
    real = AuditSession.__init__

    def spy(self, *a, **k):
        seen.update(k)
        real(self, *a, **k)
    monkeypatch.setattr(AuditSession, "__init__", spy)
    M.build_server(FrameStore(ROOT / "data/vsi/videos"), "arkitscenes/41069025", "jpeg",
                   recon_path=str(ROOT / "data/vsi/recon/41069025.npz"),
                   cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="How far is the chair from the sofa?")
    assert seen["closest_point"] and seen["question_type"] == "object_abs_distance"
    P = seen["box_points"](5.0, [0.3, 0.3, 0.7, 0.7])
    assert P is not None and len(P) > 20 and np.asarray(P).shape[1] == 3
