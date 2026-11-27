"""Forced re-click and rollback repairs.
nv_refocus: after "not visible" with no frame found, a re-click on the same frame is refused.
fix_usable: a click without reliable depth is fixed from the checker's box on that frame.
watch_accept: an unresolved object found in a fetched frame is verified there and the episode rolls back.
keep_searching: CANNOT LOCATE tells the agent to keep looking."""
import io
import json

from PIL import Image

from svh.audit.session import AuditSession


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


NV = {"ok": True, "not_visible": True, "raw": ""}
IN = {"ok": True, "boxes": [[0.1, 0.1, 0.5, 0.5]], "raw": ""}
KF = [round(x * 1.5, 2) for x in range(0, 67)]


class Reloc:
    def __init__(self, replies, tiles=()):
        self.replies, self.tiles = list(replies), list(tiles)

    def locate(self, jpeg, name):
        return self.replies.pop(0) if self.replies else IN

    def pick_tile(self, png, name, n):
        tile = self.tiles.pop(0) if self.tiles else None
        return {"tile": tile, "box": [0.45, 0.45, 0.55, 0.55]} if tile else None


def _s(tmp_path, reloc, **kw):
    (tmp_path / "reasoning").mkdir(parents=True)
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), reloc,
                     pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                     frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, act="force",
                     nv_search=True, keyframe_times=lambda: KF,
                     question="How far is the chair from the door?", no_carry=True,
                     remember=True, map_all=True, rollback=True, nv_rings=True, **kw)
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 99.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    return S


def _click(S, t=48.0, redo_of=None, u=0.2, v=0.2, usable=True):
    args = {"timestamp": t, "u": u, "v": v, "target": "chair", **({"redo_of": redo_of} if redo_of else {})}
    assert S.gate("point_to_3d", args) is None
    return S.record("point_to_3d", args, {"world": [0.8, 0.8, 0.5], "usable": usable, "timestamp_used": t}, [])


def _cid(S):
    return [c for c in S.ledger.claims.values() if c["type"] == "identity"][-1]["id"]


def _unresolve(S):
    S.pop_forced(_click(S))
    S.pop_forced(_click(S, t=60.0, redo_of=_cid(S)))
    assert S._unresolved
    return "\n".join(S.pop_feedback())


# ------------------------------------------------------------------ nv_refocus
def test_f1_not_visible_sends_the_agent_elsewhere(tmp_path):
    S = _s(tmp_path, Reloc([NV], tiles=[]), nv_refocus=True)
    S.pop_forced(_click(S))
    fb = "\n".join(S.pop_feedback())
    assert "not visible" in fb.lower() and "timestamp=48.00" not in fb and "another" in fb.lower()


def test_f1_refuses_a_re_click_on_the_same_frame_but_not_on_another(tmp_path):
    S = _s(tmp_path, Reloc([NV, IN], tiles=[]), nv_refocus=True)
    S.pop_forced(_click(S))
    cid = _cid(S)
    same = {"timestamp": 48.2, "u": 0.3, "v": 0.3, "target": "chair", "redo_of": cid}
    msg = S.gate("point_to_3d", same)
    assert msg and msg.startswith("REFUSED") and "48.00" in msg
    assert int(S.ledger.claims[cid].get("forced") or 0) == 1               # the refusal costs no forced round
    _click(S, t=55.0, redo_of=cid)
    assert S.ledger.claims[cid]["status"] == "cleared"


def test_f1_off_keeps_the_old_same_frame_instruction(tmp_path):
    S = _s(tmp_path, Reloc([NV], tiles=[]))
    S.pop_forced(_click(S))
    assert "timestamp=48.00" in "\n".join(S.pop_feedback())
    assert S.gate("point_to_3d", {"timestamp": 48.0, "u": 0.3, "v": 0.3, "target": "chair", "redo_of": _cid(S)}) is None


# ------------------------------------------------------------------ fix_usable
def test_f2_an_unusable_pixel_is_fixed_from_the_checkers_box(tmp_path):
    S = _s(tmp_path, Reloc([IN]), fix_usable=True)
    rid = _click(S, usable=False)
    cid = _cid(S)
    assert S.pop_forced(rid) is None
    assert S.ledger.claims[cid]["status"] == "fixed"
    assert S.verified and S.verified[-1]["name"] == "chair" and S.verified[-1]["world"] == [1.2, 1.2, 0.5]
    assert "FIXED" in "\n".join(S.pop_feedback())


def test_f2_without_a_box_stays_a_forced_redo(tmp_path):
    S = _s(tmp_path, Reloc([NV]), fix_usable=True)
    rid = _click(S, usable=False)
    f = S.pop_forced(rid)
    assert f and S.ledger.claims[_cid(S)]["status"] == "pending"


def test_f2_off_keeps_the_forced_redo(tmp_path):
    S = _s(tmp_path, Reloc([IN]))
    assert S.pop_forced(_click(S, usable=False))


# ------------------------------------------------------------------ watch_accept
def test_r1_the_watch_verifies_a_found_object_and_rolls_back(tmp_path):
    S = _s(tmp_path, Reloc([NV, NV, IN], tiles=[]), watch_accept=True)
    _unresolve(S)
    a = S._unresolved["chair"]["rid"]
    rid = S.record("get_frame", {"timestamp": 70.0}, {}, [{"frame_index": 2100, "t": 70.0}])
    rb = S.pop_rollback()
    assert rb and rb["result_a"] == a and rb["result_b"] == rid and rb["world"] == [1.2, 1.2, 0.5]
    assert "chair" not in S.unlocatable and S.verified[-1]["name"] == "chair"
    assert "look" in rb["replacement"]


def test_r1_off_only_points_the_agent_at_the_box(tmp_path):
    S = _s(tmp_path, Reloc([NV, NV, IN], tiles=[]))
    _unresolve(S)
    S.record("get_frame", {"timestamp": 70.0}, {}, [{"frame_index": 2100, "t": 70.0}])
    assert S.pop_rollback() is None and "click it there" in "\n".join(S.pop_feedback())


# ------------------------------------------------------------------ keep_searching
def test_r2_cannot_locate_keeps_the_agent_searching(tmp_path):
    fb = _unresolve(_s(tmp_path, Reloc([NV, NV], tiles=[]), keep_searching=True))
    assert "Do not use any position for the chair" in fb and "cannot be determined" not in fb
    assert "look for it" in fb.lower()


def test_r2_off_keeps_the_old_text(tmp_path):
    assert "cannot be determined" in _unresolve(_s(tmp_path, Reloc([NV, NV], tiles=[])))


# ------------------------------------------------------------------ wiring
def test_harness_forwards_the_e9_switches(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from svh.harnesses import base as B
    flags = {"SVH_AUDIT_NV_REFOCUS": "1", "SVH_AUDIT_FIX_USABLE": "1", "SVH_AUDIT_WATCH_ACCEPT": "1",
             "SVH_AUDIT_KEEP_SEARCHING": "1"}
    for k, v in {"SVH_AUDIT": "1", **flags}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3.8-27b",
                         condition_id="x", out_dir=tmp_path,
                         cfg={"geometry": {"recon_root": "data/vsi/recon"}, "cogmap": {"enabled": True}})
    item = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="q", options=None, question_type="")
    env = B.mcp_config_json(item.video_key, ac, item)["mcpServers"]["svh-frames"]["env"]
    assert all(env.get(k) == "1" for k in flags)
