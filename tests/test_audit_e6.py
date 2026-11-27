"""Deferred verification and trace rollback (SVH_AUDIT_MAP_ALL, SVH_AUDIT_ROLLBACK): an object that cannot be located
at step A is watched for, and a later verified click rolls the episode back to A."""
import io
import json

from PIL import Image

from svh.audit.session import AuditSession
from vsi_data import needs_scene


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


OUT = {"ok": True, "boxes": [[0.6, 0.6, 0.9, 0.9]], "raw": ""}
IN = {"ok": True, "boxes": [[0.1, 0.1, 0.5, 0.5]], "raw": ""}
NV = {"ok": True, "not_visible": True, "raw": ""}
KF = [float(x) for x in range(0, 101, 2)]


class Reloc:
    def __init__(self, replies):
        self.replies = list(replies)

    def locate(self, jpeg, name):
        return self.replies.pop(0) if self.replies else IN

    def pick_tile(self, png, name, n):
        return None


def _s(tmp_path, replies, rollback=True, map_all=True):
    (tmp_path / "reasoning").mkdir(parents=True)
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), Reloc(replies),
                     pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                     frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, act="force",
                     nv_search=True, keyframe_times=lambda: KF,
                     question="How far is the chair from the door?", no_carry=True,
                     global_search=True, remember=True, map_all=map_all, rollback=rollback)
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 100.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    return S


def _click(S, u=0.2, v=0.2, t=50.0, redo_of=None, target="chair"):
    args = {"timestamp": t, "u": u, "v": v, "target": target, **({"redo_of": redo_of} if redo_of else {})}
    assert S.gate("point_to_3d", args) is None
    return S.record("point_to_3d", args, {"world": [round(u * 4, 3), round(v * 4, 3), 0.5], "usable": True,
                                          "timestamp_used": t}, [])


def _frame(S, t=60.0):
    assert S.gate("get_frame", {"timestamp": t}) is None
    return S.record("get_frame", {"timestamp": t}, {}, [{"frame_index": int(t * 30), "t": t}])


def _cannot_locate(S):
    """Three failing clicks on the chair; returns the CANNOT LOCATE result id."""
    _click(S)
    cid = [c for c in S.ledger.claims.values() if c["type"] == "identity"][-1]["id"]
    _click(S, redo_of=cid)
    rid = _click(S, redo_of=cid)
    assert "CANNOT LOCATE the chair" in "\n".join(S.pop_feedback())
    S.pop_forced(rid)
    return rid


def test_an_unresolved_object_is_exposed_in_later_looks(tmp_path):
    S = _s(tmp_path, [OUT, OUT, OUT, NV])
    rid_a = _cannot_locate(S)
    _frame(S)
    fb = "\n".join(S.pop_feedback())
    assert "UNRESOLVED" in fb and "chair" in fb and rid_a in fb


def test_the_auditor_watches_fetched_frames_for_it(tmp_path):
    S = _s(tmp_path, [OUT, OUT, OUT, IN])                  # the 4th look is the watch on the fetched frame
    _cannot_locate(S)
    _frame(S, t=60.0)
    fb = "\n".join(S.pop_feedback())
    assert "visible in this frame" in fb and "timestamp=60.00" in fb


def test_a_later_verified_click_requests_a_rollback_to_step_a(tmp_path):
    S = _s(tmp_path, [OUT, OUT, OUT, NV, IN])
    rid_a = _cannot_locate(S)
    _frame(S)
    S.pop_feedback()
    rid_b = _click(S, u=0.3, v=0.3, t=60.0)                # a new click on the chair passes
    rb = S.pop_rollback()
    assert rb and rb["marker"] == f"[result {rid_a}]" and rb["result_b"] == rid_b
    assert "ROLLED BACK" in rb["replacement"] and "[1.2, 1.2, 0.5]" in rb["replacement"]
    assert S.pop_rollback() is None
    rows = [json.loads(x) for x in S.ledger.path.read_text().splitlines()]
    assert sum(r.get("kind") == "rollback_request" for r in rows) == 1


def test_only_one_rollback_per_episode(tmp_path):
    S = _s(tmp_path, [OUT, OUT, OUT, NV, IN] + [OUT, OUT, OUT, NV, IN])
    _cannot_locate(S)
    _frame(S)
    _click(S, u=0.3, v=0.3, t=60.0)
    assert S.pop_rollback()
    S.pop_feedback()
    _click(S, target="door")
    cid = [c for c in S.ledger.claims.values() if c["type"] == "identity"][-1]["id"]
    _click(S, target="door", redo_of=cid)
    _click(S, target="door", redo_of=cid)
    _frame(S)
    _click(S, u=0.3, v=0.3, t=62.0, target="door")
    assert S.pop_rollback() is None


def test_every_verification_goes_to_the_map(tmp_path):
    S = _s(tmp_path, [IN, OUT, OUT, OUT])
    _click(S, target="door", u=0.3, v=0.3)                 # verified first time
    _cannot_locate(S)                                      # chair: unresolved
    ups = S.pop_map_updates()
    kinds = {(u["kind"], u["name"]) for u in ups}
    assert ("verified", "door") in kinds and ("unresolved", "chair") in kinds
    assert S.pop_map_updates() == []


def test_without_the_flags_e5_is_unchanged(tmp_path):
    S = _s(tmp_path, [OUT, OUT, OUT, IN, IN], rollback=False, map_all=False)
    _cannot_locate(S)
    _frame(S)
    assert "UNRESOLVED" not in "\n".join(S.pop_feedback())
    _click(S, u=0.3, v=0.3, t=60.0)
    assert S.pop_rollback() is None and S.pop_map_updates() == []


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@needs_scene()
def test_server_writes_the_rollback_request_and_the_map(tmp_path, monkeypatch):
    import asyncio
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_PART_NAMES": "object",
                 "SVH_AUDIT_ACT": "force", "SVH_AUDIT_NV_SEARCH": "1", "SVH_AUDIT_NO_CARRY": "1",
                 "SVH_AUDIT_GLOBAL_SEARCH": "1", "SVH_AUDIT_REMEMBER": "1", "SVH_AUDIT_MAP_ALL": "1",
                 "SVH_AUDIT_ROLLBACK": "1"}.items():
        monkeypatch.setenv(k, v)
    far = {"ok": True, "boxes": [[0.0, 0.0, 0.1, 0.1]], "raw": ""}
    near = {"ok": True, "boxes": [[0.4, 0.5, 0.6, 0.7]], "raw": ""}
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: Reloc([far, far, far, NV, near]))
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), "arkitscenes/41069025", "jpeg",
                         recon_path=str(ROOT / "data/vsi/recon/41069025.npz"),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="How far is the chair from the sofa?")
    asyncio.run(srv.call_tool("video_info", {}))
    asyncio.run(srv.call_tool("describe_video", {"text": "A living room with a sofa and chairs."}))
    click = {"timestamp": 5.0, "u": 0.5, "v": 0.6, "target": "chair"}
    asyncio.run(srv.call_tool("point_to_3d", click))
    asyncio.run(srv.call_tool("point_to_3d", {**click, "redo_of": "c1"}))
    r = asyncio.run(srv.call_tool("point_to_3d", {**click, "redo_of": "c1"}))
    assert "CANNOT LOCATE" in r.content[0].text
    g = asyncio.run(srv.call_tool("get_frame", {"timestamp": 8.0}))
    g = g[0] if isinstance(g, tuple) else g
    assert "UNRESOLVED" in json.dumps([getattr(b, "text", "") for b in (g.content if hasattr(g, "content") else g)])
    asyncio.run(srv.call_tool("point_to_3d", {**click, "timestamp": 8.0}))
    rb = [json.loads(p.read_text()) for p in (tmp_path / "cogmap").rglob("rollback.json")]
    assert len(rb) == 1 and rb[0]["marker"].startswith("[result r") and "ROLLED BACK" in rb[0]["replacement"]
    objs = [o for p in (tmp_path / "cogmap").rglob("map.json") for o in json.loads(p.read_text()).get("objects", [])]
    assert any(o["id"] == "chair" and o.get("world") for o in objs)


def test_harness_forwards_the_e6_switches(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from svh.harnesses import base as B
    for k, v in {"SVH_AUDIT": "1", "SVH_PROMPT_VARIANT": "E3", "SVH_AUDIT_MAP_ALL": "1",
                 "SVH_AUDIT_ROLLBACK": "1"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3.8-27b",
                         condition_id="x", out_dir=tmp_path,
                         cfg={"geometry": {"recon_root": "data/vsi/recon"}, "cogmap": {"enabled": True}})
    item = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How far is the chair from the sofa?",
                           options=None, question_type="object_abs_distance")
    env = B.mcp_config_json(item.video_key, ac, item)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_MAP_ALL"] == "1" and env["SVH_AUDIT_ROLLBACK"] == "1"
