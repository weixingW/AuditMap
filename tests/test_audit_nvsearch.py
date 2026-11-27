"""SVH_AUDIT_NV_SEARCH: a "not visible" click on a question object searches the neighbouring keyframes (a lettered
mosaic, then a box look) and is rejected with the found frame attached."""
import io

from PIL import Image

from svh.audit.mosaic import letter_grid, neighbour_times
from svh.audit.relocalize import parse_tile
from svh.audit.session import AuditSession
from types import SimpleNamespace

from svh.harnesses import base as B
from vsi_data import needs_scene

ITEM = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How many chairs?",
                       options=None, question_type="object_counting")


def _ac(tmp_path):
    return B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3.8-27b",
                           condition_id="x", out_dir=tmp_path,
                           cfg={"geometry": {"recon_root": "data/vsi/recon"}, "cogmap": {"enabled": True}})


def _jpeg(c=200):
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (c, c, c)).save(b, format="JPEG")
    return b.getvalue()


NV = {"ok": True, "not_visible": True, "raw": ""}
OUT = {"ok": True, "boxes": [[0.6, 0.6, 0.9, 0.9]], "raw": ""}
FOUND = {"ok": True, "boxes": [[0.4, 0.4, 0.6, 0.6]], "raw": ""}
IN = {"ok": True, "boxes": [[0.1, 0.1, 0.5, 0.5]], "raw": ""}


class Reloc:
    def __init__(self, replies, tile="B"):
        self.replies, self.tile, self.asked_tile = list(replies), tile, []

    def locate(self, jpeg, name):
        return self.replies.pop(0) if self.replies else IN

    def pick_tile(self, png, name, n):
        self.asked_tile.append((name, n))
        return {"tile": self.tile, "box": [0.45, 0.45, 0.55, 0.55]} if self.tile else None


KF = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0]


def _s(tmp_path, reloc, question="How far is the chair from the door?"):
    (tmp_path / "reasoning").mkdir()
    return AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), reloc,
                        pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                        frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, visible=False, act="force",
                        fix_points=True, report="precise", force_on=("usable", "notvisible"), nv_search=True,
                        keyframe_times=lambda: KF, question=question)


def _click(S, obj="chair", usable=True, u=0.2, v=0.2, t=3.0):
    args = {"timestamp": t, "u": u, "v": v, "object": obj}
    assert S.gate("point_to_3d", args) is None
    return S.record("point_to_3d", args, {"world": [0.8, 0.8, 0.5], "usable": usable, "timestamp_used": t}, [])


def test_neighbour_times_are_the_keyframes_around_the_click_without_it():
    # offsets -6,-4,-2,-1,+1,+2,+4,+6 s snapped to keyframes, the clicked keyframe and duplicates dropped
    assert neighbour_times(KF, 3.0) == [0.0, 1.0, 2.0, 4.0, 5.0, 7.0, 9.0]
    assert neighbour_times([3.0], 3.0) == []


def test_letter_grid_tiles_every_frame():
    png = letter_grid([_jpeg(50), _jpeg(100), _jpeg(150)])
    im = Image.open(io.BytesIO(png))
    assert im.size[0] == 4 * 320 and im.size[1] > 240


def test_parse_tile():
    assert parse_tile('{"tile": "c", "box": [100, 200, 300, 400]}', 8) == {"tile": "C", "box": [0.1, 0.2, 0.3, 0.4]}
    assert parse_tile('{"tile": "B"}', 8) == {"tile": "B", "box": None}
    assert parse_tile('{"not_visible": true}', 8) is None
    assert parse_tile('{"tile": "H"}', 3) is None            # no such tile


def test_not_visible_on_a_question_object_is_rejected_with_the_found_frame(tmp_path):
    R = Reloc([NV, FOUND], tile="B")
    S = _s(tmp_path, R)
    rid = _click(S)
    f = S.pop_forced(rid)
    nb = neighbour_times(KF, 3.0)
    assert f and f["t"] == nb[1] and f["click"] is None and f["boxes"] == [[0.4, 0.4, 0.6, 0.6]]
    fb = "\n".join(S.pop_feedback())
    assert "REJECTED" in fb and "chair" in fb and f"t={nb[1]:.2f}" in fb and "no 3D point" in fb
    assert R.asked_tile == [("chair", len(nb))]
    msg = S.gate("birdseye_map", {})
    assert msg and "REFUSED" in msg
    _click(S, u=0.5, v=0.5, t=nb[1])                         # re-click in the found frame, on the object
    assert S.gate("birdseye_map", {}) is None


def test_not_visible_on_an_object_the_question_does_not_name_is_left_alone(tmp_path):
    R = Reloc([NV])
    S = _s(tmp_path, R)
    rid = _click(S, obj="lamp")
    assert S.pop_forced(rid) is None and S.pop_feedback() == [] and R.asked_tile == []


def test_a_failed_search_neither_rejects_nor_reports(tmp_path):
    S = _s(tmp_path, Reloc([NV], tile=None))
    rid = _click(S)
    assert S.pop_forced(rid) is None and S.pop_feedback() == []
    assert S.gate("birdseye_map", {}) is None


def test_outside_the_box_is_not_forced_when_not_in_force_on(tmp_path):
    S = _s(tmp_path, Reloc([OUT]))
    rid = _click(S)
    assert S.pop_forced(rid) is None and S.pop_feedback() == []
    assert S.gate("birdseye_map", {}) is None


def test_no_depth_is_still_forced(tmp_path):
    S = _s(tmp_path, Reloc([OUT]))
    rid = _click(S, usable=False)
    assert S.pop_forced(rid) and "depth" in "\n".join(S.pop_feedback())


def test_da9_switches_reach_the_server(monkeypatch, tmp_path):
    for k, v in {"SVH_AUDIT": "1", "SVH_PROMPT_VARIANT": "D", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0",
                 "SVH_AUDIT_VISIBLE": "0", "SVH_AUDIT_ACT": "force", "SVH_AUDIT_FIX": "1",
                 "SVH_AUDIT_REPORT": "precise", "SVH_AUDIT_FORCE_ON": "usable,notvisible",
                 "SVH_AUDIT_NV_SEARCH": "1"}.items():
        monkeypatch.setenv(k, v)
    env = B.mcp_config_json(ITEM.video_key, _ac(tmp_path), ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_FORCE_ON"] == "usable,notvisible" and env["SVH_AUDIT_NV_SEARCH"] == "1"


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@needs_scene()
def test_server_returns_the_found_frame_for_a_question_object(tmp_path, monkeypatch):
    import asyncio
    from mcp.types import CallToolResult
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_VISIBLE": "0",
                 "SVH_AUDIT_ACT": "force", "SVH_AUDIT_FIX": "1", "SVH_AUDIT_REPORT": "precise",
                 "SVH_AUDIT_FORCE_ON": "usable,notvisible", "SVH_AUDIT_NV_SEARCH": "1"}.items():
        monkeypatch.setenv(k, v)
    # tile D (~7.07 s) has depth at the box centre; tile A (t=0) has none, and the search would give up silently.
    R = Reloc([NV, {"ok": True, "boxes": [[0.3, 0.4, 0.7, 0.8]], "raw": ""}], tile="D")
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: R)
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), "arkitscenes/41069025", "jpeg",
                         recon_path=str(ROOT / "data/vsi/recon/41069025.npz"),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="How far is the chair from the sofa?")
    r = asyncio.run(srv.call_tool("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.6, "object": "chair"}))
    assert isinstance(r, CallToolResult) and [b.type for b in r.content] == ["text", "image"]
    text = r.content[0].text
    assert "REJECTED" in text and "visible at t=" in text and r.structuredContent is None
    assert R.asked_tile and R.asked_tile[0][0] == "chair" and "t=7.07s" in text
