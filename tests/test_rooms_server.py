"""The room layer in the tools and the cognitive map (SVH_ROOMS=1): point_to_3d, video_info and birdseye_map report
rooms, map objects carry their room, and nothing changes when the flag is off."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace


from svh.cogmap.schema import CogMap, ObjectRef
from svh.harnesses import base as B
from vsi_data import needs_scene

ROOT = Path(__file__).resolve().parents[1]
RECON = ROOT / "data/vsi/recon/41069025.npz"
needs_recon = needs_scene()
ITEM = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How many chairs?",
                       options=None, question_type="object_counting")


def _text(res):
    if isinstance(res, tuple):
        res = res[0]
    if hasattr(res, "content"):              # audited tools return a CallToolResult
        res = res.content
    return "\n".join(b.text for b in res if getattr(b, "text", None))


def _server(monkeypatch, tmp_path, rooms: bool):
    for k in ("SVH_AUDIT", "SVH_ROOMS"):
        monkeypatch.delenv(k, raising=False)
    if rooms:
        monkeypatch.setenv("SVH_ROOMS", "1")
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), ITEM.video_key, "jpeg", recon_path=str(RECON),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question=ITEM.question)
    return lambda n, a: asyncio.run(srv.call_tool(n, a))


@needs_recon
def test_point_to_3d_reports_the_room_and_the_map_keeps_it(monkeypatch, tmp_path):
    call = _server(monkeypatch, tmp_path, rooms=True)
    out = json.loads(_text(call("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.6, "object": "chair",
                                               "name": "chair"})))
    assert out["room"] and out["room"].startswith("R")
    meta = json.loads(_text(call("map_view", {})))
    assert next(o for o in meta["objects"] if o["id"] == "chair")["room"] == out["room"]


@needs_recon
def test_video_info_and_birdseye_list_the_rooms(monkeypatch, tmp_path):
    call = _server(monkeypatch, tmp_path, rooms=True)
    vi = json.loads(_text(call("video_info", {})))
    assert vi["rooms"] and vi["rooms"][0]["room"] == "R1" and "rooms_note" in vi
    be = json.JSONDecoder().raw_decode(_text(call("birdseye_map", {})))[0]
    assert [r["room"] for r in be["rooms"]] == [r["room"] for r in vi["rooms"]]


@needs_recon
def test_without_the_flag_nothing_mentions_rooms(monkeypatch, tmp_path):
    call = _server(monkeypatch, tmp_path, rooms=False)
    out = json.loads(_text(call("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.6, "object": "chair",
                                               "name": "chair"})))
    assert "room" not in out
    assert "rooms" not in json.loads(_text(call("video_info", {})))
    meta = json.loads(_text(call("map_view", {})))
    assert "room" not in next(o for o in meta["objects"] if o["id"] == "chair")


def test_a_map_without_rooms_serialises_as_before():
    m = CogMap(video_key="v", question_id="1", duration=10.0, objects=[ObjectRef(id="chair", name="chair")])
    assert "room" not in m.to_dict()["objects"][0]
    m.objects[0].room = "R2"
    assert CogMap.from_dict(m.to_dict()).objects[0].room == "R2"


def test_the_harness_forwards_the_room_flag(monkeypatch, tmp_path):
    monkeypatch.setenv("SVH_ROOMS", "1")
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="m", condition_id="x",
                         out_dir=tmp_path, cfg={"geometry": {"recon_root": "data/vsi/recon"}, "cogmap": {"enabled": True}})
    env = B.mcp_config_json(ITEM.video_key, ac, ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_ROOMS"] == "1"


class _Reloc:
    def locate(self, jpeg, name):
        return {"ok": True, "boxes": [[0.3, 0.3, 0.7, 0.8]], "u": 0.5, "v": 0.55, "raw": "stub"}


@needs_recon
def test_the_audited_e8_server_reports_rooms(monkeypatch, tmp_path):
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_LIVE": "1",
                 "SVH_AUDIT_PART_NAMES": "object", "SVH_AUDIT_IDENTITY_CHECK": "box", "SVH_AUDIT_ACT": "force",
                 "SVH_AUDIT_NV_SEARCH": "1", "SVH_AUDIT_NO_CARRY": "1", "SVH_AUDIT_REMEMBER": "1",
                 "SVH_AUDIT_MAP_ALL": "1", "SVH_AUDIT_ROLLBACK": "1", "SVH_AUDIT_NV_RINGS": "1",
                 "SVH_AUDIT_CLOSEST": "1", "SVH_QUESTION_TYPE": "object_counting", "SVH_ROOMS": "1"}.items():
        monkeypatch.setenv(k, v)
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: _Reloc())
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), ITEM.video_key, "jpeg", recon_path=str(RECON),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question=ITEM.question)
    call = lambda n, a: asyncio.run(srv.call_tool(n, a))
    t = _text(call("video_info", {}))
    assert '"rooms": [{"room": "R1"' in t and "rooms_note" in t
    call("describe_video", {"text": "A living room with a sofa and two chairs."})
    t = _text(call("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.55, "object": "chair", "name": "chair"}))
    assert '"room": "R' in t
