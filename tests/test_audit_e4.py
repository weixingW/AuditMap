"""Neighbour-frame search (SVH_AUDIT_NV_SEARCH) and no-carry rejection (SVH_AUDIT_NO_CARRY) in the visible audit."""
import io

from PIL import Image

from svh.audit.session import AuditSession
from vsi_data import needs_scene


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


NV = {"ok": True, "not_visible": True, "raw": ""}
OUT = {"ok": True, "boxes": [[0.6, 0.6, 0.9, 0.9]], "raw": ""}
IN = {"ok": True, "boxes": [[0.1, 0.1, 0.5, 0.5]], "raw": ""}
FOUND = {"ok": True, "boxes": [[0.4, 0.4, 0.6, 0.6]], "raw": ""}


class Reloc:
    def __init__(self, replies, tile=None):
        self.replies, self.tile = list(replies), tile

    def locate(self, jpeg, name):
        return self.replies.pop(0) if self.replies else IN

    def pick_tile(self, png, name, n):
        return {"tile": self.tile, "box": [0.45, 0.45, 0.55, 0.55]} if self.tile else None


def _s(tmp_path, reloc):
    (tmp_path / "reasoning").mkdir(parents=True)
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), reloc,
                     pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                     frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, act="force",
                     nv_search=True, keyframe_times=lambda: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                     question="How far is the chair from the door?", no_carry=True)
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 30.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    return S


def _click(S, u=0.2, v=0.2, t=3.0, redo_of=None, world=(0.8, 0.8, 0.5), target="chair"):
    args = {"timestamp": t, "u": u, "v": v, "target": target, **({"redo_of": redo_of} if redo_of else {})}
    assert S.gate("point_to_3d", args) is None
    return S.record("point_to_3d", args, {"world": list(world), "usable": True, "timestamp_used": t}, [])


def _cid(S):
    return [c for c in S.ledger.claims.values() if c["type"] == "identity"][-1]["id"]


def test_a_failed_click_is_rejected_in_e3s_own_protocol_words(tmp_path):
    S = _s(tmp_path, Reloc([OUT, IN]))
    rid = _click(S)
    assert S.pop_forced(rid)                               # no point; the frame comes back instead
    cid = _cid(S)
    fb = "\n".join(S.pop_feedback())
    assert "REJECTED" in fb and f'redo_of="{cid}"' in fb and 'target="chair"' in fb
    assert "REFUSED" in (S.gate("birdseye_map", {}) or "")   # the gate holds until the redo
    assert S.gate("get_frame", {"timestamp": 3.0}) is None
    _click(S, u=0.3, v=0.3, redo_of=cid)
    assert S.ledger.claims[cid]["status"] == "cleared" and S.gate("birdseye_map", {}) is None


def test_not_visible_comes_back_with_the_neighbouring_frame(tmp_path):
    S = _s(tmp_path, Reloc([NV, FOUND], tile="B"))
    f = S.pop_forced(_click(S))
    assert f and f["click"] is None and f["boxes"] == [[0.4, 0.4, 0.6, 0.6]]
    assert "visible at t=" in "\n".join(S.pop_feedback())


def test_after_two_rejections_e4_says_the_object_cannot_be_located(tmp_path):
    S = _s(tmp_path, Reloc([OUT, OUT, OUT]))
    _click(S)
    cid = _cid(S)
    _click(S, redo_of=cid)
    S.pop_feedback()
    rid = _click(S, redo_of=cid)
    f = S.pop_forced(rid)
    assert f and f.get("text_only")
    fb = "\n".join(S.pop_feedback())
    assert "CANNOT LOCATE" in fb and cid in fb
    assert S.gate("birdseye_map", {}) is None and "chair" in S.unlocatable


def test_e3_without_the_new_rules_is_unchanged(tmp_path):
    (tmp_path / "reasoning").mkdir()
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), Reloc([OUT]),
                     pixel_to_room=lambda t, u, v: ([u, v, 0.5], True), frame_jpeg=lambda t: _jpeg(),
                     mode="B", audit_values=False)
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 30.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    rid = _click(S)
    assert S.pop_forced(rid) is None                       # the point is returned and a redo requested
    assert "PENDING" in "\n".join(S.pop_feedback())


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@needs_scene()
def test_server_e4_rejects_with_a_frame_and_takes_the_redo(tmp_path, monkeypatch):
    import asyncio
    from mcp.types import CallToolResult
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_PART_NAMES": "object",
                 "SVH_AUDIT_ACT": "force", "SVH_AUDIT_NV_SEARCH": "1", "SVH_AUDIT_NO_CARRY": "1"}.items():
        monkeypatch.setenv(k, v)
    far = {"ok": True, "boxes": [[0.0, 0.0, 0.1, 0.1]], "raw": ""}
    near = {"ok": True, "boxes": [[0.4, 0.5, 0.6, 0.7]], "raw": ""}
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: Reloc([far, near]))
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), "arkitscenes/41069025", "jpeg",
                         recon_path=str(ROOT / "data/vsi/recon/41069025.npz"),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="How far is the chair from the sofa?")
    asyncio.run(srv.call_tool("video_info", {}))
    asyncio.run(srv.call_tool("describe_video", {"text": "A living room with a sofa and chairs."}))
    click = {"timestamp": 5.0, "u": 0.5, "v": 0.6, "target": "chair"}
    r = asyncio.run(srv.call_tool("point_to_3d", click))
    assert isinstance(r, CallToolResult) and [b.type for b in r.content] == ["text", "image"]
    text = r.content[0].text
    assert "REJECTED" in text and 'redo_of="c1"' in text and '"world"' not in text
    ok = asyncio.run(srv.call_tool("point_to_3d", {**click, "redo_of": "c1"}))
    assert isinstance(ok, CallToolResult) and '"world"' in ok.content[0].text


def test_harness_accepts_e3_with_the_new_rules(monkeypatch, tmp_path, fake_recon):
    from types import SimpleNamespace
    from svh.harnesses import base as B
    for k, v in {"SVH_AUDIT": "1", "SVH_PROMPT_VARIANT": "E3", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0",
                 "SVH_AUDIT_ACT": "force", "SVH_AUDIT_NV_SEARCH": "1", "SVH_AUDIT_NO_CARRY": "1"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3.8-27b",
                         condition_id="x", out_dir=tmp_path,
                         cfg={"geometry": {"recon_root": fake_recon("arkitscenes/41069025")}, "cogmap": {"enabled": True}})
    item = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How far is the chair from the sofa?",
                           options=None, question_type="object_abs_distance")
    env = B.mcp_config_json(item.video_key, ac, item)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_NO_CARRY"] == "1" and env["SVH_AUDIT_ACT"] == "force"
    assert B.prompt_version_for(item, ac) == "prompt_v5_varE3"
