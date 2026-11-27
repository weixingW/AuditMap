"""Rollback fork (SVH_ROLLBACK_FORK=1): the state at a rollback is kept, and after the episode a no-rollback branch is
replayed from it, so each triggered episode yields both outcomes from one prefix."""
import io
import json

from PIL import Image

from svh.audit.session import AuditSession
from svh.gateway.app import splice_branch
from vsi_data import needs_scene


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


class Reloc:
    def locate(self, jpeg, name):
        return {"ok": True, "boxes": [[0.1, 0.1, 0.5, 0.5]], "raw": ""}


def _s(tmp_path, name, rollback=True):
    (tmp_path / name / "reasoning").mkdir(parents=True)
    S = AuditSession(tmp_path / name / "audit", "codex-q1", str(tmp_path / name / "reasoning"), Reloc(),
                     pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                     frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, act="force", nv_search=True,
                     keyframe_times=lambda: [0.0, 1.5, 3.0], question="How far is the chair from the door?",
                     no_carry=True, remember=True, map_all=True, rollback=rollback, nv_rings=True)
    return S


def _prefix(S):
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 9.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    args = {"timestamp": 1.5, "u": 0.2, "v": 0.2, "target": "chair"}
    assert S.gate("point_to_3d", args) is None
    S.record("point_to_3d", args, {"world": [0.8, 0.8, 0.5], "usable": True, "timestamp_used": 1.5}, [])


def test_audit_state_round_trips_and_ids_continue(tmp_path):
    a = _s(tmp_path, "a")
    _prefix(a)
    assert a.verified and a.ledger.description
    b = _s(tmp_path, "b", rollback=False)
    b.import_state(a.export_state())
    assert b.verified == a.verified and b.ledger.description == a.ledger.description
    assert b.ledger.peek_result_id() == a.ledger.peek_result_id() != "r1"
    assert b.rollback is False                      # configuration is the branch's own, never the snapshot's
    assert b.gate("get_frame", {"timestamp": 3.0}) is None      # no "call video_info / describe_video first"


def test_exported_state_is_plain_data(tmp_path):
    import pickle
    a = _s(tmp_path, "a")
    _prefix(a)
    st = a.export_state()
    pickle.loads(pickle.dumps(st))
    assert set(st) == {"session", "ledger"}
    assert not {"reloc", "ledger", "rollback", "live", "_ingested_line"} & set(st["session"])


def test_splice_puts_the_snapshot_before_the_branch_turns():
    snap = [{"role": "user", "content": "prompt"}, {"role": "assistant", "content": "A"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": "B"}]}]
    first = [{"role": "user", "content": "prompt"}]
    assert splice_branch(snap, first, 1) == snap                         # the first call sees exactly the snapshot
    later = first + [{"role": "assistant", "content": "C"}, {"role": "user", "content": "D"}]
    assert splice_branch(snap, later, 1) == snap + later[1:]


def _gw(tmp_path):
    from fastapi.testclient import TestClient
    from svh.gateway.app import create_app

    class Upstream:
        local_models = {"qwen3.8-27b"}

        def __init__(self):
            self.sent = []

        async def messages(self, ant):
            self.sent.append(ant)
            return 200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                         "usage": {"input_tokens": 10, "output_tokens": 2}}

    app = create_app()
    app.state.client = up = Upstream()
    return TestClient(app, client=("127.0.0.1", 50000)), up


def _call(i, name="point_to_3d"):
    return {"type": "function_call", "call_id": f"c{i}", "name": name, "arguments": "{}"}


def _out(i, text):
    return {"type": "function_call_output", "call_id": f"c{i}", "output": text}


HIST = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "question"}]},
        _call(1), _out(1, "[audit] CANNOT LOCATE the chair\n[result r5]"),
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "use the sofa"}]},
        _call(2, "get_frame"), _out(2, "[result r6] frame"),
        _call(3), _out(3, "[result r7] {\"world\": [1, 2, 0.5]}")]


def test_the_gateway_keeps_the_unrolled_history_and_the_budget_when_it_rolls_back(tmp_path):
    c, up = _gw(tmp_path)
    (tmp_path / "map.json").write_text(json.dumps({"objects": [], "anchors": []}))
    c.post("/sessions/codex-q1/cogmap", json={"json": str(tmp_path / "map.json")})
    body = lambda h: {"model": "qwen3.8-27b", "input": h, "stream": False}
    c.post("/s/codex-q1/v1/responses", json=body(HIST[:3]))
    (tmp_path / "rollback.json").write_text(json.dumps({"marker": "[result r5]", "replacement": "ROLLED BACK"}))
    c.post("/s/codex-q1/v1/responses", json=body(HIST))
    snap = json.loads((tmp_path / "rollback_snapshot.json").read_text())
    assert "use the sofa" in json.dumps(snap["messages"]) and len(snap["messages"]) == 7   # NOT cut
    assert snap["usage"]["model_calls"] == 1 and snap["usage"]["input_tokens"] == 10


def test_a_branch_session_sees_the_snapshot_first_and_inherits_the_spent_budget(tmp_path):
    c, up = _gw(tmp_path)
    (tmp_path / "map.json").write_text(json.dumps({"objects": [], "anchors": []}))
    c.post("/sessions/codex-q1/cogmap", json={"json": str(tmp_path / "map.json")})
    body = lambda h: {"model": "qwen3.8-27b", "input": h, "stream": False}
    c.post("/s/codex-q1/v1/responses", json=body(HIST[:3]))
    (tmp_path / "rollback.json").write_text(json.dumps({"marker": "[result r5]", "replacement": "ROLLED BACK"}))
    c.post("/s/codex-q1/v1/responses", json=body(HIST))
    snap_msgs = json.loads((tmp_path / "rollback_snapshot.json").read_text())["messages"]
    r = c.post("/sessions/codex-q1-nrb/branch", json={"snapshot": str(tmp_path / "rollback_snapshot.json")})
    assert r.status_code == 200
    c.post("/s/codex-q1-nrb/v1/responses", json=body(HIST[:1]))                  # the branch's own first request
    assert up.sent[-1]["messages"] == snap_msgs
    later = HIST[:1] + [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "go"}]},
                        _call(9, "zoom"), _out(9, "[result r8] z")]
    c.post("/s/codex-q1-nrb/v1/responses", json=body(later))
    sent = json.dumps(up.sent[-1]["messages"])
    assert "use the sofa" in sent and "[result r8]" in sent and "ROLLED BACK" not in sent
    led = c.get("/sessions/codex-q1-nrb").json()
    assert led["model_calls"] >= 3            # 1 inherited from the snapshot + its own 2


from pathlib import Path as _P
import asyncio as _aio

_ROOT = _P(__file__).resolve().parents[1]
_RECON = _ROOT / "data/vsi/recon/41069025.npz"
_E8 = {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_LIVE": "1",
       "SVH_AUDIT_PART_NAMES": "object", "SVH_AUDIT_IDENTITY_CHECK": "box", "SVH_AUDIT_ACT": "force",
       "SVH_AUDIT_NV_SEARCH": "1", "SVH_AUDIT_NO_CARRY": "1", "SVH_AUDIT_REMEMBER": "1", "SVH_AUDIT_MAP_ALL": "1",
       "SVH_AUDIT_ROLLBACK": "1", "SVH_AUDIT_NV_RINGS": "1", "SVH_AUDIT_CLOSEST": "1",
       "SVH_QUESTION_TYPE": "object_counting"}


def _text(res):
    res = res[0] if isinstance(res, tuple) else res
    res = res.content if hasattr(res, "content") else res
    return "\n".join(getattr(b, "text", "") or "" for b in res)


def _server(monkeypatch, root, **env):
    for k, v in {**_E8, **env}.items():
        monkeypatch.setenv(k, v)
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: Reloc())
    srv = M.build_server(FrameStore(_ROOT / "data/vsi/videos"), "arkitscenes/41069025", "jpeg", recon_path=str(_RECON),
                         cogmap_root=str(root), question_id="7", question="How many chairs are here?")
    return lambda n, a: _aio.run(srv.call_tool(n, a))


@needs_scene()
def test_the_server_checkpoints_until_the_gateway_applies_the_rollback(monkeypatch, tmp_path):
    call = _server(monkeypatch, tmp_path / "cm", SVH_ROLLBACK_FORK="1")
    call("video_info", {})
    call("describe_video", {"text": "A living room."})
    qdir = next((tmp_path / "cm").rglob("map.json")).parent
    assert not (qdir / "fork_state.pkl").exists()
    (qdir / "rollback.json").write_text(json.dumps({"marker": "[result r1]", "replacement": "ROLLED BACK"}))
    call("point_to_3d", {"timestamp": 5.0, "u": 0.3, "v": 0.3, "target": "chair"})
    import pickle
    st = pickle.loads((qdir / "fork_state.pkl").read_bytes())
    assert len(st["ledger"]["results"]) == 2 and (qdir / "fork_map.json").exists()
    (qdir / "rollback_applied.json").write_text(json.dumps({"applied": True}))
    call("get_frame", {"timestamp": 6.0})
    assert len(pickle.loads((qdir / "fork_state.pkl").read_bytes())["ledger"]["results"]) == 2   # frozen at B


@needs_scene()
def test_a_branch_server_resumes_the_audit_state(monkeypatch, tmp_path):
    call = _server(monkeypatch, tmp_path / "cm", SVH_ROLLBACK_FORK="1")
    call("video_info", {})
    call("describe_video", {"text": "A living room."})
    qdir = next((tmp_path / "cm").rglob("map.json")).parent
    (qdir / "rollback.json").write_text(json.dumps({"marker": "[result r1]", "replacement": "ROLLED BACK"}))
    call("point_to_3d", {"timestamp": 5.0, "u": 0.3, "v": 0.3, "target": "chair"})
    branch = _server(monkeypatch, tmp_path / "cm_nrb", SVH_FORK_RESUME=str(qdir / "fork_state.pkl"),
                     SVH_AUDIT_ROLLBACK="0", SVH_ROLLBACK_FORK="0")
    t = _text(branch("get_frame", {"timestamp": 6.0}))
    assert "REFUSED" not in t and "[result r3]" in t


from types import SimpleNamespace as _NS


def _ac(tmp_path, root):
    from svh.harnesses import base as B
    return B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="m", condition_id="ab-s0-r0",
                           out_dir=tmp_path / "r0", cfg={"geometry": {"recon_root": "data/vsi/recon"},
                                                         "cogmap": {"enabled": True, "root": str(root)}})


_ITEM = _NS(id="7", video_key="arkitscenes/41069025", question="How many chairs?", options=None,
            question_type="object_counting")


def _rolled_back_qdir(root):
    q = root / "41069025" / "q7"
    (q / "artifacts").mkdir(parents=True)
    (q / "artifacts" / "a1.png").write_bytes(b"png")
    (q / "map.json").write_text('{"after": "rollback"}')
    (q / "fork_map.json").write_text('{"at": "B"}')
    (q / "fork_state.pkl").write_bytes(b"x")
    (q / "rollback_snapshot.json").write_text('{"messages": []}')
    (q / "rollback.json").write_text("{}")
    (q / "rollback_applied.json").write_text('{"applied": true}')
    return q


def test_no_branch_without_an_applied_rollback(tmp_path):
    from svh.harnesses import base as B
    q = _rolled_back_qdir(tmp_path / "cm")
    (q / "rollback_applied.json").write_text('{"applied": false}')
    assert B.fork_plan(_ITEM, _ac(tmp_path, tmp_path / "cm"), "codex-q7") is None


def test_the_branch_starts_from_the_map_at_the_rollback_with_rollback_off(tmp_path):
    from svh.harnesses import base as B
    q = _rolled_back_qdir(tmp_path / "cm")
    bac, snap = B.fork_plan(_ITEM, _ac(tmp_path, tmp_path / "cm"), "codex-q7")
    assert snap == str(q / "rollback_snapshot.json")
    assert bac.out_dir == tmp_path / "r0nrb" and bac.condition_id == "ab-s0-r0-nrb"
    bq = _P(bac.cfg["cogmap"]["root"]) / "41069025" / "q7"
    assert json.loads((bq / "map.json").read_text()) == {"at": "B"} and (bq / "artifacts" / "a1.png").exists()
    assert not list(bq.glob("rollback*")) and not list(bq.glob("fork_*"))
    assert bac.mcp_env["SVH_FORK_RESUME"] == str(q / "fork_state.pkl")
    assert bac.mcp_env["SVH_AUDIT_ROLLBACK"] == "0" and bac.mcp_env["SVH_AUDIT_SESSION"] == "codex-q7-nrb"


def test_mcp_env_overrides_reach_the_server(tmp_path, monkeypatch):
    from dataclasses import replace
    from svh.harnesses import base as B
    monkeypatch.setenv("SVH_AUDIT", "1")
    monkeypatch.setenv("SVH_AUDIT_ROLLBACK", "1")
    ac = replace(_ac(tmp_path, tmp_path / "cm"), mcp_env={"SVH_AUDIT_ROLLBACK": "0", "SVH_FORK_RESUME": "/x.pkl"})
    env = B.mcp_config_json(_ITEM.video_key, ac, _ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_ROLLBACK"] == "0" and env["SVH_FORK_RESUME"] == "/x.pkl"


def test_the_fork_flag_reaches_the_server(tmp_path, monkeypatch):
    from svh.harnesses import base as B
    monkeypatch.setenv("SVH_AUDIT", "1")
    monkeypatch.setenv("SVH_ROLLBACK_FORK", "1")
    env = B.mcp_config_json(_ITEM.video_key, _ac(tmp_path, tmp_path / "cm"), _ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_ROLLBACK_FORK"] == "1"
