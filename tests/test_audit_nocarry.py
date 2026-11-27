"""SVH_AUDIT_NO_CARRY: nothing that fails the audit is carried into later steps; after the second rejection the
object cannot be located."""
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


class Reloc:
    def __init__(self, replies):
        self.replies = list(replies)

    def locate(self, jpeg, name):
        return self.replies.pop(0) if self.replies else IN

    def pick_tile(self, png, name, n):
        return None                                      # the neighbourhood search finds nothing


def _s(tmp_path, replies, question="How far is the chair from the door?"):
    (tmp_path / "reasoning").mkdir(parents=True)
    return AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), Reloc(replies),
                        pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                        frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, visible=False, act="force",
                        fix_points=True, report="precise", force_on=("usable", "notvisible"), nv_search=True,
                        keyframe_times=lambda: [0.0, 1.0, 2.0, 3.0, 4.0], question=question, no_carry=True)


def _click(S, obj="chair", u=0.2, v=0.2, t=3.0, world=(0.8, 0.8, 0.5)):
    args = {"timestamp": t, "u": u, "v": v, "object": obj}
    assert S.gate("point_to_3d", args) is None
    return S.record("point_to_3d", args, {"world": list(world), "usable": True, "timestamp_used": t}, [])


def test_every_failure_kind_is_rejected_not_only_the_forced_ones(tmp_path):
    S = _s(tmp_path, [OUT])                               # "outside the box" is not in force_on
    assert S.pop_forced(_click(S))
    S2 = _s(tmp_path / "b", [NV])                         # "not visible" on an object the question does not name
    f = S2.pop_forced(_click(S2, obj="lamp"))
    assert f and f["boxes"] == []
    assert "does not find the lamp" in "\n".join(S2.pop_feedback())


def test_after_two_rejections_the_object_cannot_be_located(tmp_path):
    S = _s(tmp_path, [OUT, OUT, OUT])
    assert S.pop_forced(_click(S)) and S.pop_forced(_click(S))
    S.pop_feedback()
    rid = _click(S)
    f = S.pop_forced(rid)
    assert f and f.get("text_only")                       # no coordinates handed out, and no frame either
    fb = "\n".join(S.pop_feedback())
    assert "CANNOT LOCATE the chair" in fb and "[" not in fb.split("CANNOT LOCATE")[1].split(".")[0]
    assert S.gate("birdseye_map", {}) is None             # the hold ends: the object is settled as unknown
    assert "chair" in S.unlocatable


def test_an_earlier_verified_position_is_kept_instead(tmp_path):
    S = _s(tmp_path, [IN, OUT, OUT, OUT])
    _click(S, u=0.3, v=0.3, world=(1.2, 1.2, 0.5))        # passes: a verified position for the chair
    for _ in range(2):
        assert S.pop_forced(_click(S))
    S.pop_feedback()
    assert S.pop_forced(_click(S))
    fb = "\n".join(S.pop_feedback())
    assert "CANNOT LOCATE" not in fb and "[1.2, 1.2, 0.5]" in fb
    assert "chair" not in S.unlocatable


def test_hand_written_map_positions_must_match_a_verified_click(tmp_path):
    S = _s(tmp_path, [IN, OUT, OUT, OUT])
    _click(S, obj="table", u=0.3, v=0.3, world=(1.0, 2.0, 0.7))   # verified table
    for _ in range(3):
        _click(S)                                           # chair: rejected twice, then cannot be located
    S.pop_feedback()
    patch = {"objects": [{"id": "table", "world": [1.1, 2.1, 0.7]},          # within 0.3 m of the verified table
                         {"id": "sofa", "name": "sofa", "world": [3.0, 3.0, 0.4]},  # never verified
                         {"id": "chair", "world": [0.8, 0.8, 0.5]},         # cannot be located
                         {"id": "door", "note": "no position"}],
             "anchors": [{"id": "a1", "t": 1.0}]}
    out, notes = S.audit_map_patch(patch)
    w = {o["id"]: o.get("world") for o in out["objects"]}
    assert w == {"table": [1.1, 2.1, 0.7], "sofa": None, "chair": None, "door": None}
    assert out["anchors"] == patch["anchors"]
    text = " ".join(notes)
    assert "sofa" in text and "chair" in text and "could not be located" in text and "table" not in text


def test_no_carry_switch_reaches_the_server(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from svh.harnesses import base as B
    for k, v in {"SVH_AUDIT": "1", "SVH_PROMPT_VARIANT": "D", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0",
                 "SVH_AUDIT_VISIBLE": "0", "SVH_AUDIT_ACT": "force", "SVH_AUDIT_NO_CARRY": "1"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3.8-27b",
                         condition_id="x", out_dir=tmp_path,
                         cfg={"geometry": {"recon_root": "data/vsi/recon"}, "cogmap": {"enabled": True}})
    item = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How many chairs?", options=None,
                           question_type="object_counting")
    env = B.mcp_config_json(item.video_key, ac, item)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_NO_CARRY"] == "1"


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@needs_scene()
def test_server_cannot_locate_and_map_write_drop_unverified_positions(tmp_path, monkeypatch):
    import asyncio
    import json
    from mcp.types import CallToolResult
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_VISIBLE": "0",
                 "SVH_AUDIT_ACT": "force", "SVH_AUDIT_FIX": "1", "SVH_AUDIT_REPORT": "precise",
                 "SVH_AUDIT_FORCE_ON": "usable,notvisible", "SVH_AUDIT_NV_SEARCH": "1", "SVH_AUDIT_NO_CARRY": "1"}.items():
        monkeypatch.setenv(k, v)
    far = {"ok": True, "boxes": [[0.0, 0.0, 0.1, 0.1]], "raw": ""}
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: Reloc([far] * 3))
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), "arkitscenes/41069025", "jpeg",
                         recon_path=str(ROOT / "data/vsi/recon/41069025.npz"),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="How far is the chair from the sofa?")
    click = {"timestamp": 5.0, "u": 0.5, "v": 0.6, "object": "chair", "name": "chair"}
    for _ in range(2):
        r = asyncio.run(srv.call_tool("point_to_3d", click))
        assert isinstance(r, CallToolResult) and "REJECTED" in r.content[0].text
    r = asyncio.run(srv.call_tool("point_to_3d", click))
    assert isinstance(r, CallToolResult) and [b.type for b in r.content] == ["text"]
    assert "CANNOT LOCATE the chair" in r.content[0].text and '"world"' not in r.content[0].text
    maps = list((tmp_path / "cogmap").rglob("map.json"))
    assert all("chair" not in [o["id"] for o in json.loads(p.read_text()).get("objects", [])] for p in maps)
    w = asyncio.run(srv.call_tool("map_write", {"patch": {"objects": [{"id": "chair", "name": "chair",
                                                                       "world": [1.0, 1.0, 0.5]}]}}))
    w = w[0] if isinstance(w, tuple) else w
    text = "\n".join(b.text for b in (w.content if isinstance(w, CallToolResult) else w) if getattr(b, "text", None))
    assert "could not be located" in text
    for p in (tmp_path / "cogmap").rglob("map.json"):
        for o in json.loads(p.read_text()).get("objects", []):
            assert not (o["id"] == "chair" and o.get("world"))
