"""Map quality and hygiene."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest

from svh.cogmap import CogMapStore
from svh.cogmap.render import _layout, MIN_THUMB_W, THUMB
from svh.cogmap.schema import MapError
from svh.gateway.app import create_app
from fastapi.testclient import TestClient
from vsi_data import needs_scene


def _store(tmp_path, qid="1") -> CogMapStore:
    pytest.importorskip("cv2")
    for npz in sorted(glob.glob("data/vsi/recon/*.npz")):
        vid = Path(npz).stem
        for ds in ("scannet", "scannetpp", "arkitscenes"):
            if Path(f"data/vsi/videos/{ds}/{vid}.mp4").exists():
                return CogMapStore(root=tmp_path, video_key=f"{ds}/{vid}", question_id=qid,
                                   recon_path=npz, video_root="data/vsi/videos", duration=30.0)
    pytest.skip("needs a cached reconstruction (data/vsi/recon) with its video (data/vsi/videos)")


# ---------------------------------------------------------------- pseudo-anchors at t=0
def test_a_timeless_render_cannot_invent_an_anchor(tmp_path) -> None:
    """t=None must soft-fail on an unknown id instead of creating an anchor at t=0."""
    s = _store(tmp_path)
    res = s.attach_rendered("plan_a", "birdseye", b"x", t=None)
    assert res["ok"] is False
    assert "no anchor" in res["error"]
    assert not s.json_path.exists() or not any(
        a["id"] == "plan_a" for a in json.loads(s.json_path.read_text())["anchors"])


def test_a_timeless_render_still_files_onto_an_existing_anchor(tmp_path) -> None:
    s = _store(tmp_path)
    s.attach_rendered("m1", "keyframe", b"\x89PNG\r\n\x1a\n", t=4.0)
    ok = s.attach_rendered("m1", "birdseye", b"plan-bytes", t=None, source="birdseye_map")
    assert ok["ok"] is True
    m = json.loads(s.json_path.read_text())
    a = next(x for x in m["anchors"] if x["id"] == "m1")
    assert any(e["slot"] == "birdseye" for e in a["extra"])
    assert a["t"] == 4.0, "filing a timeless render must not move the anchor"


# ---------------------------------------------------------------- extras collapsing
def test_two_elevation_slabs_at_one_anchor_both_survive(tmp_path) -> None:
    s = _store(tmp_path)
    s.attach_rendered("m1", "keyframe", b"\x89PNG\r\n\x1a\n", t=4.0)
    s.attach_rendered("m1", "elevation", b"low-slab", t=None,
                      source="elevation_slice 0.00-0.40 m")
    s.attach_rendered("m1", "elevation", b"high-slab", t=None,
                      source="elevation_slice 0.80-1.20 m")
    a = next(x for x in json.loads(s.json_path.read_text())["anchors"] if x["id"] == "m1")
    elevs = [e for e in a["extra"] if e["slot"] == "elevation"]
    assert len(elevs) == 2, f"expected both slabs, got {[e['source'] for e in elevs]}"
    assert len({e["path"] for e in elevs}) == 2, "the two slabs must be different files"
    assert {Path(e["path"]).read_bytes() for e in elevs} == {b"low-slab", b"high-slab"}


# ---------------------------------------------------------------- revision ordering
def test_revisions_carry_an_order(tmp_path) -> None:
    s = _store(tmp_path)
    s.register_object("stool", [1.0, 0.5, 0.2], name="stool")
    s.register_object("stool", [1.4, 0.5, 0.2])
    s.register_object("stool", [1.9, 0.5, 0.2])
    revs = json.loads(s.json_path.read_text())["revisions"]
    steps = [r["step"] for r in revs]
    assert len(revs) >= 2, revs
    assert len(set(steps)) > 1, f"revisions must not all share a step: {steps}"
    assert steps == sorted(steps), f"revision steps must increase: {steps}"


# ---------------------------------------------------------------- forward references
def test_an_anchor_may_name_an_object_before_registering_it(tmp_path) -> None:
    s = _store(tmp_path)
    m, log = s.apply({"anchors": [{"id": "m2", "t": 6.0,
                                   "event": {"name": "two chairs",
                                             "description": "by the table",
                                             "objects": ["chair_a"], "notes": ""}}]})
    assert any(a.id == "m2" for a in m.anchors), "the anchor must survive"
    assert m.anchor("m2").event.description == "by the table", "the note must survive"
    stub = m.object("chair_a")
    assert stub is not None and "stub" in stub.note
    assert any("auto-created" in x for x in log)


def test_a_malformed_forward_reference_is_still_rejected(tmp_path) -> None:
    """Auto-creating stubs must not become a way to smuggle invalid ids into the map."""
    s = _store(tmp_path)
    with pytest.raises(MapError):
        s.apply({"anchors": [{"id": "m3", "t": 7.0,
                              "event": {"name": "x", "description": "", "notes": "",
                                        "objects": ["Bad-Id"]}}]})


# ---------------------------------------------------------------- artifact cleanup
def test_removing_an_anchor_deletes_its_artifacts(tmp_path) -> None:
    s = _store(tmp_path)
    s.attach_rendered("m4", "keyframe", b"\x89PNG\r\n\x1a\n", t=8.0)
    a = next(x for x in json.loads(s.json_path.read_text())["anchors"] if x["id"] == "m4")
    art = Path(a["visual"]["keyframe"]["path"])
    assert art.exists()
    s.apply({"remove_anchors": ["m4"]})
    assert not art.exists(), "the artifact file outlived its anchor"


# ---------------------------------------------------------------- aspect ratio
def test_thumbnails_keep_their_aspect_ratio_at_every_scale() -> None:
    native = THUMB[0] / THUMB[1]
    for n in (1, 6, 12, 20, 30, 49, 60, 80, 120, 400):
        for extra in (False, True):
            for slots in (1, 2, 3):
                (tw, th), *_ = _layout(n, extra, slots)
                assert tw >= MIN_THUMB_W - 1, (n, extra, slots, tw)
                assert abs(tw / th - native) < 0.05, (
                    f"n={n} extra={extra} slots={slots}: {tw}x{th} is {tw / th:.2f}:1, "
                    f"native {native:.2f}:1")


# ---------------------------------------------------------------- cross-condition leak
def test_reset_clears_the_cogmap_registration() -> None:
    """Session ids repeat across conditions, so a stale map must not reach a later forced turn."""
    c = TestClient(create_app(), client=("127.0.0.1", 50000))
    c.post("/sessions/claude_code-q1709/cogmap",
           json={"json": "/tmp/x/map.json", "png": "/tmp/x/map.png"})
    assert c.get("/healthz").status_code == 200
    body = c.post("/sessions/claude_code-q1709/cogmap", json={"json": "/tmp/x/map.json"}).json()
    assert body["cogmap_json"] == "/tmp/x/map.json"
    assert body["cogmap_png"] is None, "an absent png must clear, not persist"
    c.post("/sessions/claude_code-q1709/reset")
    after = c.post("/sessions/claude_code-q1709/cogmap", json={}).json()
    assert after["cogmap_json"] is None and after["cogmap_png"] is None


def test_measurement_quality_survives_map_storage_and_view(tmp_path) -> None:
    """A coordinate's low-depth warning must survive its public map copy."""
    s = _store(tmp_path)
    quality = {"tool": "point_to_3d", "confidence": 0.3, "usable": False,
               "timestamp_used": 4.0, "pixel": [0.4, 0.5],
               "unit": "m", "coordinate_frame": "room"}
    assert s.register_object("stool", [1., 2., .4], measurement=quality)["ok"]
    quality["usable"] = True  # changing the caller's dict cannot change stored provenance
    assert s.load().object("stool").measurement["usable"] is False
    _, public = s.view_png()
    assert public["objects"][0]["measurement"]["confidence"] == .3
    assert public["objects"][0]["measurement"]["usable"] is False
    assert "depth usable=False" in (s.dir / "map.html").read_text()


def test_freehand_map_edits_cannot_inherit_or_fabricate_quality(tmp_path) -> None:
    s = _store(tmp_path)
    quality = {"tool": "point_to_3d", "confidence": .9, "usable": True}
    assert s.register_object("stool", [1., 2., .4], measurement=quality)["ok"]
    s.apply({"objects": [{"id": "stool", "note": "same measurement"}]})
    assert s.load().object("stool").measurement == quality
    s.apply({"objects": [{"id": "stool", "world": [8., 2., .4],
                          "measurement": quality},
                         {"id": "chair", "name": "chair", "world": [3., 2., .4],
                          "measurement": quality}]})
    assert all(o.measurement is None for o in s.load().objects)
    assert any(r.field_ == "measurement" for r in s.load().revisions)


def test_new_measurement_updates_quality_even_at_the_same_coordinate(tmp_path) -> None:
    s = _store(tmp_path)
    point = [1., 2., .4]
    poor = {"tool": "point_to_3d", "confidence": .3, "usable": False}
    good = {"tool": "point_to_3d", "confidence": .9, "usable": True}
    assert s.register_object("stool", point, measurement=poor)["ok"]
    assert s.register_object("stool", point, measurement=good)["ok"]
    assert s.load().object("stool").measurement == good
    assert any(r.field_ == "measurement" for r in s.load().revisions)


def test_legacy_map_coordinates_have_unknown_quality() -> None:
    from svh.cogmap.schema import CogMap
    old = {"video_key": "x", "question_id": "1", "duration": 4.,
           "objects": [{"id": "stool", "name": "stool", "world": [1., 2., .4]}]}
    assert CogMap.from_dict(old).object("stool").measurement is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True])
def test_invalid_coordinates_do_not_enter_the_map(tmp_path, bad) -> None:
    s = _store(tmp_path)
    result = s.register_object("stool", [bad, 2., .4])
    assert result["ok"] is False
    assert not s.json_path.exists()


# ---------------------------------------------------------------- event written as a bare string
def test_a_string_event_is_kept_as_the_event_name(tmp_path) -> None:
    s = _store(tmp_path)
    m, _ = s.apply({"anchors": [{"id": "a1", "t": 0.0, "event": "ceiling lamp identified"}],
                    "objects": [{"id": "ceiling_lamp", "name": "ceiling lamp"}]})
    assert m.anchors[0].event.name == "ceiling lamp identified"


# ---------------------------------------------------------------- object id written as a phrase
_REC = Path("data/vsi/recon/41069025.npz")


@needs_scene()
def test_point_to_3d_records_a_spaced_object_name_under_its_canonical_id(tmp_path, monkeypatch) -> None:
    import asyncio
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    monkeypatch.delenv("SVH_AUDIT", raising=False)
    srv = M.build_server(FrameStore("data/vsi/videos"), "arkitscenes/41069025", "jpeg", recon_path=str(_REC),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="How long is the heater?")
    r = asyncio.run(srv.call_tool("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.6,
                                                  "object": "Room Heater", "name": "room heater"}))
    text = r.content[0].text if hasattr(r, "content") else r[0][0].text
    assert "NOT recorded" not in text and "room_heater" in text
    objs = [o for p in (tmp_path / "cogmap").rglob("map.json") for o in json.loads(p.read_text()).get("objects", [])]
    assert [o["id"] for o in objs] == ["room_heater"]


# ---------------------------------------------------------------- one attachment that cannot be drawn
def test_an_attachment_that_cannot_be_drawn_does_not_discard_the_patch(tmp_path, monkeypatch) -> None:
    """Only the attachment that cannot be drawn is skipped, and the log says why."""
    s = _store(tmp_path)
    real = s._render

    def render(kind, t, aid, **kw):
        if kind == "depth":
            raise ValueError("this keyframe has almost no confident geometry")
        return real(kind, t, aid, **kw)
    monkeypatch.setattr(s, "_render", render)
    m, log = s.apply({"anchors": [{"id": "a1", "t": 0.0, "attach": ["keyframe", "depth"]}],
                      "objects": [{"id": "sofa", "name": "sofa", "world": [0.0, 0.0, 0.4]}]})
    assert "keyframe" in m.anchors[0].visual and [o.id for o in m.objects] == ["sofa"]
    assert any("depth" in x and "no confident geometry" in x for x in log)


# ---------------------------------------------------------------- birdseye marks written loosely
@needs_scene()
@pytest.mark.parametrize("mark,n", [([-0.6, 0.5, 0.9], 1),                 # one point, not wrapped: IndexError
                                    ([[-0.6, 0.5], [0.2, 0.1, 0.4]], 2)])  # a floor-plan [x, y]: "must be [x, y, z]"
def test_birdseye_map_reads_a_single_point_and_a_floor_plan_point(tmp_path, monkeypatch, mark, n) -> None:
    import asyncio
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    monkeypatch.delenv("SVH_AUDIT", raising=False)
    srv = M.build_server(FrameStore("data/vsi/videos"), "arkitscenes/41069025", "jpeg", recon_path=str(_REC),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="Where is the sofa?")
    r = asyncio.run(srv.call_tool("birdseye_map", {"mark": mark}))
    items = r.content if hasattr(r, "content") else r
    items = items[0] if isinstance(items, tuple) else items
    texts = [c.text for c in items if getattr(c, "type", "") == "text"]
    info = json.JSONDecoder().raw_decode(next(t for t in texts if t.lstrip().startswith("{")).lstrip())[0]
    assert len(info["marks"]) == n


# ---------------------------------------------------------------- standpoint_view errors that say what to do
@needs_scene()
@pytest.mark.parametrize("args,expect", [
    # standing above a point to look down at it
    ({"stand_at": [0, 0, 1.5], "face_towards": [0, 0, 0]}, "birdseye_map"),
    # Segments instead of points: numpy's "only length-1 arrays can be converted to Python scalars".
    ({"stand_at": [0, 0, 1.5], "face_towards": [1, 1, 1], "targets": [[[1, 0, 0], [1, 1, 0]]]}, "one [x, y, z] point"),
    # An object name where a coordinate goes: "could not convert string to float: 'sofa'".
    ({"stand_at": ["sofa"], "face_towards": [1, 1, 1]}, "point_to_3d"),
])
def test_standpoint_view_errors_say_how_to_call_it(tmp_path, monkeypatch, args, expect) -> None:
    import asyncio
    from mcp.server.fastmcp.exceptions import ToolError
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    monkeypatch.delenv("SVH_AUDIT", raising=False)
    srv = M.build_server(FrameStore("data/vsi/videos"), "arkitscenes/41069025", "jpeg", recon_path=str(_REC),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="Where is the sofa?")
    with pytest.raises(ToolError) as e:
        asyncio.run(srv.call_tool("standpoint_view", args))
    assert expect in str(e.value)


# ---------------------------------------------------------------- a patch sent as broken JSON text
@needs_scene()
def test_map_write_says_when_a_patch_string_is_broken_json(tmp_path, monkeypatch) -> None:
    import asyncio
    from mcp.server.fastmcp.exceptions import ToolError
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    monkeypatch.delenv("SVH_AUDIT", raising=False)
    srv = M.build_server(FrameStore("data/vsi/videos"), "arkitscenes/41069025", "jpeg", recon_path=str(_REC),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="Where is the sofa?")
    with pytest.raises(ToolError) as e:
        asyncio.run(srv.call_tool("map_write", {"patch": '{"objects": [{"id": "sink", "name": "sink"}]'}))
    assert "not valid JSON" in str(e.value) and "brace" in str(e.value)
    ok = asyncio.run(srv.call_tool("map_write", {"patch": '{"objects": [{"id": "sink", "name": "sink"}]}'}))
    assert '"ok": true' in str(ok)


# ---------------------------------------------------------------- clicks on Qwen's 0-1000 grid
@needs_scene()
def test_point_to_3d_refuses_coordinates_outside_the_unit_square(tmp_path, monkeypatch) -> None:
    import asyncio
    from mcp.server.fastmcp.exceptions import ToolError
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    monkeypatch.delenv("SVH_AUDIT", raising=False)
    srv = M.build_server(FrameStore("data/vsi/videos"), "arkitscenes/41069025", "jpeg", recon_path=str(_REC),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="Where is the lamp?")
    with pytest.raises(ToolError) as e:
        asyncio.run(srv.call_tool("point_to_3d", {"timestamp": 5.0, "u": 350, "v": 550}))
    assert "fractions" in str(e.value) and "0.35" in str(e.value)
    ok = asyncio.run(srv.call_tool("point_to_3d", {"timestamp": 5.0, "u": 0.35, "v": 0.55}))
    assert "world" in str(ok)
