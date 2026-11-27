"""SVH_MAP_EDIT=1 (off by default): one map object per verified click, tied to its frame; captioned frames; readable
tool results. Also SVH_MAP_RECONCILE=1 (the answer checked once against the map)."""
import asyncio
import json
from pathlib import Path

import pytest

from svh.cogmap.serialize import map_as_text, summarize_result
from tests.test_map_force import E9, ITEM, RECON, ROOT, _text, needs_recon


def _server(monkeypatch, tmp_path, edit=True, reconcile=False, caption="two chairs by a table; a window behind"):
    for k in ("SVH_AUDIT", "SVH_MAP_FORCE", "SVH_MAP_EDIT", "SVH_MAP_RECONCILE", "SVH_ROOMS", "SVH_OVERVIEW", *E9):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SVH_MAP_FORCE", "1")
    if edit:
        monkeypatch.setenv("SVH_MAP_EDIT", "1")
    if reconcile:
        monkeypatch.setenv("SVH_MAP_RECONCILE", "1")
    for k, v in {**E9, "SVH_AUDIT_DIR": str(tmp_path / "aud"), "SVH_AUDIT_GATEWAY": "http://127.0.0.1:1"}.items():
        monkeypatch.setenv(k, v)
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore

    class R:                                      # the blind checker: the chair is in the middle of the frame
        def locate(self, jpeg, name):
            return {"ok": True, "boxes": [[0.3, 0.4, 0.7, 0.8]], "raw": ""}

    calls = []

    class C:                                      # the frame captioner
        def caption(self, jpeg):
            calls.append(len(jpeg))
            return caption

    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: R())
    monkeypatch.setattr(M, "_make_captioner", lambda *a, **k: C())
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), ITEM.video_key, "jpeg", recon_path=str(RECON),
                         cogmap_root=str(tmp_path / "cm"), question_id="7", question=ITEM.question)
    call = lambda n, a: asyncio.run(srv.call_tool(n, a))
    mp = lambda: json.loads(next((tmp_path / "cm").rglob("map.json")).read_text())
    path = lambda: next((tmp_path / "cm").rglob("map.json"))
    return call, mp, path, calls


def _open(call):
    call("video_info", {})
    call("describe_video", {"text": "A living room with two chairs (first t0.0) and a table."})


@needs_recon
def test_a_verified_click_is_one_object_tied_to_the_frame_it_was_seen_in(monkeypatch, tmp_path):
    call, mp, path, _ = _server(monkeypatch, tmp_path)
    _open(call)
    call("get_frame", {"timestamp": 3.0})
    out = _text(call("point_to_3d", {"timestamp": 3.0, "u": 0.5, "v": 0.6, "object": "chair", "name": "chair",
                                     "target": "armchair"}))
    assert "REJECTED" not in out
    m = mp()
    objs = [o for o in m["objects"] if o.get("world")]
    assert len(objs) == 1, [o["id"] for o in objs]                    # not chair AND armchair
    o = objs[0]
    assert o["id"] == "chair" and o.get("verified") and o["anchors"]
    a = next(x for x in m["anchors"] if x["id"] == o["anchors"][0])
    assert abs(a["t"] - 3.0) <= 1.0 and "chair" in a["event"]["objects"]
    text = map_as_text(path(), pairwise=False)
    assert "VERIFIED" in text and "quality unknown" not in text


@needs_recon
def test_a_corrected_click_stays_one_object(monkeypatch, tmp_path):
    call, mp, path, _ = _server(monkeypatch, tmp_path)
    _open(call)
    call("get_frame", {"timestamp": 3.0})
    rej = _text(call("point_to_3d", {"timestamp": 3.0, "u": 0.1, "v": 0.1, "object": "chair", "target": "armchair"}))
    assert "REJECTED" in rej
    claim = next(r for r in mp()["results"] if r["tool"] == "point_to_3d")["claim"]
    call("point_to_3d", {"timestamp": 3.0, "u": 0.5, "v": 0.6, "object": "chair", "target": "armchair",
                         "redo_of": claim})
    objs = [o for o in mp()["objects"] if o.get("world")]
    assert len(objs) == 1 and objs[0].get("verified") and objs[0]["anchors"]


@needs_recon
def test_an_audit_name_for_an_object_already_on_the_map_merges_into_it_by_position(monkeypatch, tmp_path):
    """The click names no object; the audit's verification lands on the map once, and a second verified click on the
    same spot under another name does not add a second entry."""
    call, mp, path, _ = _server(monkeypatch, tmp_path)
    _open(call)
    call("get_frame", {"timestamp": 3.0})
    call("point_to_3d", {"timestamp": 3.0, "u": 0.5, "v": 0.6, "target": "chair"})
    call("point_to_3d", {"timestamp": 3.0, "u": 0.5, "v": 0.6, "target": "armchair"})
    assert len([o for o in mp()["objects"] if o.get("world")]) == 1


@needs_recon
def test_every_new_frame_on_the_map_gets_a_one_line_caption(monkeypatch, tmp_path):
    call, mp, path, calls = _server(monkeypatch, tmp_path)
    _open(call)
    call("get_frame", {"timestamp": 3.0})
    call("get_frame", {"timestamp": 3.3})                                # same second: no second caption
    call("zoom", {"timestamp": 3.0, "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5})   # a crop is not captioned
    a = [x for x in mp()["anchors"] if abs(x["t"] - 3.0) <= 0.5]
    assert len(a) == 1 and a[0]["event"]["description"].startswith("two chairs")
    assert len(calls) == 1
    assert "two chairs by a table" in map_as_text(path(), pairwise=False)


@needs_recon
def test_a_failed_caption_leaves_the_frame_on_the_map(monkeypatch, tmp_path):
    call, mp, path, calls = _server(monkeypatch, tmp_path, caption="")
    _open(call)
    out = _text(call("get_frame", {"timestamp": 3.0}))
    assert "filed on the map" in out and len(mp()["anchors"]) >= 1


@needs_recon
def test_nothing_changes_without_the_flag(monkeypatch, tmp_path):
    call, mp, path, calls = _server(monkeypatch, tmp_path, edit=False)
    _open(call)
    call("get_frame", {"timestamp": 3.0})
    call("point_to_3d", {"timestamp": 3.0, "u": 0.5, "v": 0.6, "object": "chair", "name": "chair",
                         "target": "armchair"})
    assert not calls
    m = mp()
    assert not any(o.get("verified") for o in m["objects"])
    assert not any((a.get("event") or {}).get("description") for a in m["anchors"])


def test_tool_results_are_kept_as_one_line_of_findings():
    bird = ('[result r2] {"grid_spacing_m": 1.0, "metres_per_pixel": 0.0192, "map_origin_m": [-2.5, -1.41], '
            '"window_wd_m": [4.99, 3.29], "marks": [{"label": "A", "world": [-1.92, 0.23, 0.8]}], '
            '"points_drawn": 5779924, "area_m2": 10.44, "rect_area_m2": 10.44, "extent_m": [4.19, 2.49], '
            '"clipped_fraction": 0.0017, "occupied_area_m2": 5.45, "area_note": "..."}')
    s = summarize_result("birdseye_map", bird)
    assert "10.44" in s and "4.19" in s and "grid_spacing" not in s and "A" in s
    slab = ('[result r5] {"height_band_m": [0.75, 1.0], "grid_spacing_m": 1.0, "points_in_band": 1184628, '
            '"area_m2": 8.74, "extent_m": [4.2, 2.08], "occupied_area_m2": 2.39}')
    s = summarize_result("elevation_slice", slab)
    assert "0.75" in s and "2.39" in s and "points_in_band" not in s
    sp = ('[result r22] {"stand_at": [-0.2, -1.1, 1.18], "targets": [{"index": 0, "world": [-1.92, 0.23, 0.8], '
          '"forward_m": 1.33, "lateral_m": -1.72, "distance_m": 2.17, "bearing_deg": -52.3, "side": "left"}]}')
    s = summarize_result("standpoint_view", sp)
    assert "2.17" in s and "left" in s and "-52" in s
    click = ("[audit] c2 (identity: refrigerator) VERIFIED after correction: the refrigerator is at "
             "[-0.837, 0.701, 1.242], seen at t=2.75s (your earlier click at t=2.75s was not on it).")
    s = summarize_result("point_to_3d", click)
    assert "refrigerator" in s and "-0.84" in s and "corrected" in s.lower()
    assert summarize_result("depth_overlay", "[result r9] {not json") != ""


def test_the_map_text_shows_summaries_and_frame_objects(tmp_path):
    m = {"video_key": "v", "question_id": "1", "duration": 10.0,
         "objects": [{"id": "chair", "name": "chair", "world": [0, 0, 0], "anchors": ["f00030"],
                      "verified": "verified by the audit at t=3.0s"}],
         "anchors": [{"id": "f00030", "t": 3.0, "event": {"description": "two chairs by a table",
                                                         "objects": ["chair"]}}],
         "results": [{"rid": "r2", "tool": "birdseye_map", "result": '[result r2] {"grid_spacing_m": 1.0}',
                      "summary": "floor plan: area 10.44 m2", "audit": "none"}]}
    p = tmp_path / "map.json"
    p.write_text(json.dumps(m))
    t = map_as_text(p, pairwise=False)
    assert "floor plan: area 10.44 m2" in t and "grid_spacing" not in t
    assert "two chairs by a table" in t and "VERIFIED" in t and "quality unknown" not in t
    assert "objects on this frame: chair" in t


@needs_recon
def test_the_answer_is_checked_once_against_the_map(monkeypatch, tmp_path):
    call, mp, path, _ = _server(monkeypatch, tmp_path, reconcile=True)
    _open(call)
    call("get_frame", {"timestamp": 3.0})
    first = _text(call("submit_answer", {"answer": "3"}))
    assert "answer recorded" not in first and "two chairs" in first.lower()
    second = _text(call("submit_answer", {"answer": "3"}))
    assert "answer recorded" in second


@needs_recon
def test_without_reconcile_the_first_answer_is_recorded(monkeypatch, tmp_path):
    call, mp, path, _ = _server(monkeypatch, tmp_path)
    _open(call)
    assert "answer recorded" in _text(call("submit_answer", {"answer": "3"}))


def test_the_harness_forwards_the_e14_flags(monkeypatch, tmp_path):
    from svh.harnesses import base as B
    for k, v in {**E9, "SVH_PROMPT_VARIANT": "E3", "SVH_MAP_FORCE": "1", "SVH_MAP_EDIT": "1",
                 "SVH_MAP_RECONCILE": "1"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="m", condition_id="x",
                         out_dir=tmp_path / "r0", cfg={"geometry": {"recon_root": "data/vsi/recon"},
                                                       "cogmap": {"enabled": True, "root": str(tmp_path / "cm")}})
    env = B.mcp_config_json(ITEM.video_key, ac, ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env.get("SVH_MAP_EDIT") == "1" and env.get("SVH_MAP_RECONCILE") == "1"


@needs_recon
def test_a_zoom_on_an_unfiled_frame_files_the_whole_frame_with_its_caption(monkeypatch, tmp_path):
    call, mp, path, calls = _server(monkeypatch, tmp_path)
    _open(call)
    call("zoom", {"timestamp": 7.0, "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5})
    a = [x for x in mp()["anchors"] if abs(x["t"] - 7.0) <= 0.5]
    assert len(a) == 1 and "keyframe" in a[0]["visual"] and a[0]["extra"]
    assert a[0]["event"]["description"].startswith("two chairs")


@needs_recon
def test_frame_notes_can_be_switched_off_while_the_edits_stay(monkeypatch, tmp_path):
    """SVH_MAP_CAPTION=0 drops the frame notes and keeps the edit fixes."""
    monkeypatch.setenv("SVH_MAP_CAPTION", "0")
    call, mp, path, calls = _server(monkeypatch, tmp_path)
    _open(call)
    call("get_frame", {"timestamp": 3.0})
    call("point_to_3d", {"timestamp": 3.0, "u": 0.5, "v": 0.6, "object": "chair", "name": "chair", "target": "armchair"})
    m = mp()
    assert not calls and not any((a.get("event") or {}).get("description") for a in m["anchors"])
    objs = [o for o in m["objects"] if o.get("world")]
    assert len(objs) == 1 and objs[0].get("verified") and objs[0]["anchors"]


def test_the_no_notes_addendum_does_not_promise_notes():
    from svh import prompt as P
    assert "mapeditn" in P.PROMPT_ADDENDA and "note" not in P.PROMPT_ADDENDA["mapeditn"].lower()
    assert "VERIFIED" in P.PROMPT_ADDENDA["mapeditn"]
