"""SVH_MAP_FORCE=1: every fetched frame, one frame of every replay and every tool result goes onto the cognitive map by
itself and stays there; audit verdicts update the filed results; and the gateway can show the map text on every turn
(SVH_MAP_INJECT_TEXT=1). Off by default."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from svh import prompt as P
from svh.cogmap.serialize import map_as_text
from svh.harnesses import base as B
from vsi_data import needs_scene

ROOT = Path(__file__).resolve().parents[1]
RECON = ROOT / "data/vsi/recon/41069025.npz"
needs_recon = needs_scene()
ITEM = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How many chairs?",
                       options=None, question_type="object_counting", ground_truth="2")
E9 = {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_LIVE": "1",
      "SVH_AUDIT_IDENTITY_CHECK": "box", "SVH_AUDIT_ACT": "force", "SVH_AUDIT_MAP_ALL": "1",
      "SVH_AUDIT_NO_CARRY": "1", "SVH_AUDIT_REMEMBER": "1"}


def _text(res):
    if isinstance(res, tuple):
        res = res[0]
    if hasattr(res, "content"):
        res = res.content
    return "\n".join(b.text for b in res if getattr(b, "text", None))


def _server(monkeypatch, tmp_path, force=True, audit=False):
    for k in ("SVH_AUDIT", "SVH_MAP_FORCE", "SVH_ROOMS", *E9):
        monkeypatch.delenv(k, raising=False)
    if force:
        monkeypatch.setenv("SVH_MAP_FORCE", "1")
    if audit:
        for k, v in {**E9, "SVH_AUDIT_DIR": str(tmp_path / "aud")}.items():
            monkeypatch.setenv(k, v)
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore

    class R:                                      # the blind checker: the chair is in the middle of the frame
        def locate(self, jpeg, name):
            return {"ok": True, "boxes": [[0.3, 0.4, 0.7, 0.8]], "raw": ""}
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: R())
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), ITEM.video_key, "jpeg", recon_path=str(RECON),
                         cogmap_root=str(tmp_path / "cm"), question_id="7", question=ITEM.question)
    call = lambda n, a: asyncio.run(srv.call_tool(n, a))
    return call, lambda: json.loads(next((tmp_path / "cm").rglob("map.json")).read_text())


@needs_recon
def test_a_fetched_frame_is_filed_on_the_map_without_an_anchor(monkeypatch, tmp_path):
    call, mp = _server(monkeypatch, tmp_path)
    out = _text(call("get_frame", {"timestamp": 3.0}))
    assert "filed on the map" in out and "NOT ON THE MAP" not in out
    a = mp()["anchors"]
    assert len(a) == 1 and abs(a[0]["t"] - 3.0) < 0.6 and "keyframe" in a[0]["visual"]


@needs_recon
def test_frames_in_the_same_second_share_one_entry_and_the_map_holds_at_most_48(monkeypatch, tmp_path):
    call, mp = _server(monkeypatch, tmp_path)
    call("get_frame", {"timestamp": 3.0})
    call("get_frame", {"timestamp": 3.4})
    assert len(mp()["anchors"]) == 1
    from svh.tools.frames import FrameStore
    dur = FrameStore(ROOT / "data/vsi/videos").info(ITEM.video_key).duration
    ts = [round(5.0 + 1.1 * k, 2) for k in range(60) if 5.0 + 1.1 * k < dur - 0.5]
    outs = [_text(call("get_frame", {"timestamp": t})) for t in ts]
    assert len(mp()["anchors"]) == min(48, 1 + len(ts))
    if len(ts) >= 48:
        assert "merged" in outs[-1]


@needs_recon
def test_a_zoom_is_filed_under_the_frame_it_crops(monkeypatch, tmp_path):
    call, mp = _server(monkeypatch, tmp_path)
    call("get_frame", {"timestamp": 3.0})
    out = _text(call("zoom", {"timestamp": 3.2, "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5}))
    assert "filed on the map" in out
    a = mp()["anchors"]
    assert len(a) == 1 and a[0]["extra"] and "keyframe" in a[0]["visual"]


@needs_recon
def test_replay_keeps_the_frame_it_is_told_to_or_the_middle_one(monkeypatch, tmp_path):
    call, mp = _server(monkeypatch, tmp_path)
    out = _text(call("replay", {"n": 5, "start_time": 0.0, "end_time": 8.0}))
    assert "filed on the map" in out
    a = mp()["anchors"]
    assert len(a) == 1 and 3.0 <= a[0]["t"] <= 5.0                         # the middle of 0, 2, 4, 6, 8
    call("replay", {"n": 5, "start_time": 10.0, "end_time": 18.0, "keep": 16.0})
    assert any(abs(x["t"] - 16.0) < 0.6 for x in mp()["anchors"])


@needs_recon
def test_tool_results_stay_on_the_map_and_the_audit_updates_them(monkeypatch, tmp_path):
    call, mp = _server(monkeypatch, tmp_path, audit=True)
    call("video_info", {})
    call("describe_video", {"text": "A living room with chairs."})
    call("get_frame", {"timestamp": 3.0})
    rej = _text(call("point_to_3d", {"timestamp": 3.0, "u": 0.1, "v": 0.1, "target": "chair", "name": "chair"}))
    assert "REJECTED" in rej
    res = mp()["results"]
    first = next(r for r in res if r["tool"] == "point_to_3d")
    assert first["audit"] == "rejected" and first["claim"]
    call("point_to_3d", {"timestamp": 3.0, "u": 0.5, "v": 0.6, "target": "chair", "name": "chair",
                         "redo_of": first["claim"]})
    res = mp()["results"]
    assert next(r for r in res if r["claim"] == first["claim"] and r is not res[-1])["audit"] == "corrected"
    assert "TOOL RESULTS" in map_as_text(next((tmp_path / "cm").rglob("map.json")))


@needs_recon
def test_an_unaudited_click_becomes_a_map_object(monkeypatch, tmp_path):
    call, mp = _server(monkeypatch, tmp_path)
    call("point_to_3d", {"timestamp": 3.0, "u": 0.5, "v": 0.6, "name": "chair"})
    call("point_to_3d", {"timestamp": 5.0, "u": 0.4, "v": 0.6, "name": "chair"})
    objs = [o for o in mp()["objects"] if o["name"] == "chair"]
    assert len(objs) == 2 and all(o["world"] for o in objs)                  # two clicks, two entries, never merged
    assert [r["tool"] for r in mp()["results"]].count("point_to_3d") == 2


@needs_recon
def test_nothing_is_forced_by_default(monkeypatch, tmp_path):
    call, _ = _server(monkeypatch, tmp_path, force=False)
    assert "NOT ON THE MAP" in _text(call("get_frame", {"timestamp": 3.0}))
    assert not list((tmp_path / "cm").rglob("map.json")) or not json.loads(
        next((tmp_path / "cm").rglob("map.json")).read_text()).get("anchors")


def test_the_map_text_is_injected_once_and_kept_current():
    from svh.gateway.app import COGMAP_TEXT_SENTINEL, inject_cogmap_text
    msgs = [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
    m1, ok = inject_cogmap_text(msgs, "MAP v1")
    m2, _ = inject_cogmap_text(m1 + [{"role": "assistant", "content": [{"type": "text", "text": "a"}]},
                                     {"role": "user", "content": [{"type": "text", "text": "r"}]}], "MAP v2")
    flat = json.dumps(m2)
    assert ok and flat.count(COGMAP_TEXT_SENTINEL) == 1 and "MAP v2" in flat and "MAP v1" not in flat
    assert inject_cogmap_text(msgs, "") == (msgs, False)


def test_the_harness_forwards_the_flag_and_has_the_addendum(monkeypatch, tmp_path, fake_recon):
    for k, v in {**E9, "SVH_PROMPT_VARIANT": "E3", "SVH_MAP_FORCE": "1", "SVH_PROMPT_ADDENDUM": "mapforce2"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="m", condition_id="x",
                         out_dir=tmp_path / "r0", cfg={"geometry": {"recon_root": fake_recon(ITEM.video_key)},
                                                       "cogmap": {"enabled": True, "root": str(tmp_path / "cm")}})
    env = B.mcp_config_json(ITEM.video_key, ac, ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env.get("SVH_MAP_FORCE") == "1"
    assert "mapforce2" in P.PROMPT_ADDENDA and "automatically" in B.question_prompt(ITEM, ac)


# ---------------------------------------------------------------- the per-turn map text and the 64-frame opening overview
def test_the_injected_map_text_can_leave_out_the_click_point_distances(tmp_path):
    """SVH_MAP_INJECT_PAIRWISE=0 omits the pairwise click-point distances from the per-turn map text."""
    m = {"video_key": "v", "question_id": "1", "duration": 10.0, "video_description": "OVERVIEW: 2 chairs (first at 1s)",
         "objects": [{"id": "a", "name": "chair", "world": [0, 0, 0]}, {"id": "b", "name": "table", "world": [1, 0, 0]}]}
    p = tmp_path / "map.json"
    p.write_text(json.dumps(m))
    assert "PAIRWISE DISTANCES" in map_as_text(p)
    t = map_as_text(p, pairwise=False)
    assert "PAIRWISE DISTANCES" not in t and "VIDEO OVERVIEW" in t and "2 chairs" in t


def test_addenda_can_be_combined(monkeypatch, tmp_path, fake_recon):
    for k, v in {**E9, "SVH_PROMPT_VARIANT": "E3", "SVH_PROMPT_ADDENDUM": "mapforce2,overview"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="m", condition_id="x",
                         out_dir=tmp_path / "r0", cfg={"geometry": {"recon_root": fake_recon(ITEM.video_key)},
                                                       "cogmap": {"enabled": True, "root": str(tmp_path / "cm")}})
    p = B.question_prompt(ITEM, ac)
    assert P.PROMPT_ADDENDA["mapforce2"].strip()[:60] in p and P.PROMPT_ADDENDA["overview"].strip()[:60] in p
    assert B.prompt_version_for(ITEM, ac).endswith("+mapforce2,overview")
    monkeypatch.setenv("SVH_PROMPT_ADDENDUM", "mapforce2,nosuch")
    with pytest.raises(ValueError):
        B.question_prompt(ITEM, ac)


@needs_recon
def test_the_overview_shows_64_frames_in_four_mosaics(monkeypatch, tmp_path):
    monkeypatch.setenv("SVH_OVERVIEW", "1")
    call, mp = _server(monkeypatch, tmp_path, audit=True)
    res = call("video_info", {})
    blocks = res[0] if isinstance(res, tuple) else res
    blocks = blocks.content if hasattr(blocks, "content") else blocks
    imgs = [b for b in blocks if getattr(b, "type", "") == "image"]
    txt = _text(res)
    assert len(imgs) == 4 and txt.count("r1.t") == 64
    assert json.loads(_text(call("describe_video", {"text": "chairs: 2 (first t=1.0s)"})))["ok"]
    assert "chairs: 2" in map_as_text(next((tmp_path / "cm").rglob("map.json")))


# ---------------------------------------------------------------- opening anchors picked from the overview (SVH_OVERVIEW_ANCHORS)
def _tiles(text):
    import re as _re
    return [float(x) for x in _re.findall(r"r1\.t([\d.]+)", text)]


@needs_recon
def test_the_opening_anchors_are_the_overview_tiles_the_agent_picks(monkeypatch, tmp_path):
    monkeypatch.setenv("SVH_OVERVIEW", "1")
    monkeypatch.setenv("SVH_OVERVIEW_ANCHORS", "1")
    call, mp = _server(monkeypatch, tmp_path, audit=True)
    tiles = _tiles(_text(call("video_info", {})))
    pick = [tiles[3], tiles[20], tiles[41]]
    out = json.loads(_text(call("describe_video", {"text": "chairs: 2 (first t=3s)", "anchors": [p + 0.2 for p in pick]})))
    assert out["ok"] and len(out["anchors"]) == 3
    ts = sorted(a["t"] for a in mp()["anchors"])
    assert len(ts) == 3 and all(any(abs(t - p) < 0.05 for p in pick) for t in ts)    # snapped to the tiles shown
    assert all("keyframe" in a["visual"] for a in mp()["anchors"])


@needs_recon
def test_without_a_pick_six_evenly_spaced_overview_tiles_become_the_anchors(monkeypatch, tmp_path):
    monkeypatch.setenv("SVH_OVERVIEW", "1")
    monkeypatch.setenv("SVH_OVERVIEW_ANCHORS", "1")
    call, mp = _server(monkeypatch, tmp_path, audit=True)
    tiles = set(round(t, 2) for t in _tiles(_text(call("video_info", {}))))
    call("describe_video", {"text": "a room"})
    ts = [round(a["t"], 2) for a in mp()["anchors"]]
    assert len(ts) == 6 and all(min(abs(t - x) for x in tiles) < 0.05 for t in ts)


@needs_recon
def test_describe_video_speaks_of_the_64_frames_and_takes_anchors_only_under_the_flag(monkeypatch, tmp_path):
    from svh.tools import mcp_server as M
    monkeypatch.setenv("SVH_OVERVIEW", "1")
    monkeypatch.setenv("SVH_OVERVIEW_ANCHORS", "1")
    _server(monkeypatch, tmp_path, audit=True)
    srv = M.build_server(__import__("svh.tools.frames", fromlist=["FrameStore"]).FrameStore(ROOT / "data/vsi/videos"),
                         ITEM.video_key, "jpeg", recon_path=str(RECON), cogmap_root=str(tmp_path / "cm2"),
                         question_id="8", question=ITEM.question)
    t = {x.name: x for x in asyncio.run(srv.list_tools())}["describe_video"]
    assert "64" in t.description and "anchors" in json.dumps(t.inputSchema)
    monkeypatch.delenv("SVH_OVERVIEW_ANCHORS")
    srv = M.build_server(__import__("svh.tools.frames", fromlist=["FrameStore"]).FrameStore(ROOT / "data/vsi/videos"),
                         ITEM.video_key, "jpeg", recon_path=str(RECON), cogmap_root=str(tmp_path / "cm3"),
                         question_id="9", question=ITEM.question)
    t = {x.name: x for x in asyncio.run(srv.list_tools())}["describe_video"]
    assert "anchors" not in json.dumps(t.inputSchema)


@needs_recon
def test_the_harness_can_seed_no_anchors(monkeypatch, tmp_path):
    monkeypatch.setenv("SVH_BOOTSTRAP_ANCHORS", "0")
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root=str(ROOT / "data/vsi/videos"), model="m",
                         condition_id="x", out_dir=tmp_path / "r0",
                         cfg={"geometry": {"recon_root": str(ROOT / "data/vsi/recon")},
                              "cogmap": {"enabled": True, "root": str(tmp_path / "cm"), "bootstrap_anchors": 6}})
    info = B.bootstrap_cogmap(ITEM, ac)
    assert info is not None and info["anchors"] == 0
