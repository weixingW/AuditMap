"""Whole-video search for unsettled "not visible" clicks (SVH_AUDIT_GLOBAL_SEARCH) and corrections handed to the
map (SVH_AUDIT_REMEMBER)."""
import io
import json

from PIL import Image

from svh.audit.mosaic import global_grids, neighbour_times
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
KF = [float(x) for x in range(0, 101, 2)]                 # 51 keyframes over 100 s


class Reloc:
    """locate() answers from `replies`; pick_tile() answers from `tiles` (None = not visible in any tile)."""
    def __init__(self, replies, tiles=()):
        self.replies, self.tiles, self.picks = list(replies), list(tiles), []

    def locate(self, jpeg, name):
        return self.replies.pop(0) if self.replies else IN

    def pick_tile(self, png, name, n):
        self.picks.append(n)
        tile = self.tiles.pop(0) if self.tiles else None
        return {"tile": tile, "box": [0.45, 0.45, 0.55, 0.55]} if tile else None


def _s(tmp_path, reloc, global_search=True, remember=True):
    (tmp_path / "reasoning").mkdir(parents=True)
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), reloc,
                     pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                     frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, act="force",
                     nv_search=True, keyframe_times=lambda: KF,
                     question="How far is the chair from the door?", no_carry=True,
                     global_search=global_search, remember=remember)
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 100.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    return S


def _click(S, u=0.2, v=0.2, t=50.0, redo_of=None, target="chair"):
    args = {"timestamp": t, "u": u, "v": v, "target": target, **({"redo_of": redo_of} if redo_of else {})}
    assert S.gate("point_to_3d", args) is None
    return S.record("point_to_3d", args, {"world": [0.8, 0.8, 0.5], "usable": True, "timestamp_used": t}, [])


def _cid(S):
    return [c for c in S.ledger.claims.values() if c["type"] == "identity"][-1]["id"]


def _rows(S, kind):
    return [json.loads(x) for x in (S.ledger.path).read_text().splitlines() if json.loads(x).get("kind") == kind]


def test_global_grids_span_the_video_outside_the_searched_neighbourhood():
    near = set(neighbour_times(KF, 50.0)) | {50.0}
    grids = global_grids(KF, 50.0)
    flat = [t for g in grids for t in g]
    assert all(len(g) <= 8 for g in grids) and len(flat) == 24 and not near & set(flat)
    assert min(grids[0]) < 10 and max(grids[0]) > 90          # every grid covers the whole video


def test_nothing_nearby_sends_the_auditor_through_the_whole_video(tmp_path):
    R = Reloc([NV, FOUND], tiles=[None, "C"])               # neighbourhood: no tile; whole video, first grid: C
    S = _s(tmp_path, R)
    f = S.pop_forced(_click(S))
    assert f and f["click"] is None and f["boxes"] == [[0.4, 0.4, 0.6, 0.6]] and abs(f["t"] - 50.0) > 6
    assert "visible at t=" in "\n".join(S.pop_feedback())
    g = _rows(S, "global_search")
    assert len(g) == 1 and g[0]["found"]["t"] == f["t"]


def test_a_failed_re_click_on_the_nearby_frame_triggers_the_whole_video_once(tmp_path):
    R = Reloc([NV, FOUND, NV, FOUND, NV], tiles=["B", "A"])
    S = _s(tmp_path, R)
    f1 = S.pop_forced(_click(S))
    assert f1 and abs(f1["t"] - 50.0) <= 6                  # round 1: found nearby
    cid = _cid(S)
    f2 = S.pop_forced(_click(S, t=f1["t"], redo_of=cid))    # the re-click there is "not visible" again
    assert f2 and f2["boxes"] and len(_rows(S, "global_search")) == 1
    S.pop_feedback()
    f3 = S.pop_forced(_click(S, t=f2["t"], redo_of=cid))    # third failure: cannot locate, no second search
    assert f3 and f3.get("text_only") and len(_rows(S, "global_search")) == 1
    assert "CANNOT LOCATE" in "\n".join(S.pop_feedback())


def test_when_the_whole_video_has_nothing_the_rejection_says_so(tmp_path):
    S = _s(tmp_path, Reloc([NV], tiles=[]))
    f = S.pop_forced(_click(S))
    assert f and f["boxes"] == []
    assert "anywhere else in the video" in "\n".join(S.pop_feedback())


def test_without_the_flag_e4_is_unchanged(tmp_path):
    S = _s(tmp_path, Reloc([NV], tiles=[]), global_search=False, remember=False)
    f = S.pop_forced(_click(S))
    assert f and f["boxes"] == [] and not _rows(S, "global_search")
    assert "nor in the frames around it" in "\n".join(S.pop_feedback())


def test_a_correction_is_stated_and_handed_to_the_map(tmp_path):
    S = _s(tmp_path, Reloc([OUT, IN]))
    _click(S, t=50.0)
    cid = _cid(S)
    S.pop_feedback()
    _click(S, u=0.3, v=0.3, t=52.0, redo_of=cid)
    fb = "\n".join(S.pop_feedback())
    assert "VERIFIED" in fb and "t=52.00s" in fb and "t=50.00s" in fb and cid in fb
    c = S.pop_corrections()
    assert c == [{"name": "chair", "world": [0.8, 0.8, 0.5], "t": 52.0, "wrong_t": 50.0}]
    assert S.pop_corrections() == [] and len(_rows(S, "corrected")) == 1


def test_a_first_time_pass_is_not_a_correction(tmp_path):
    S = _s(tmp_path, Reloc([IN]))
    _click(S)
    assert "VERIFIED" not in "\n".join(S.pop_feedback()) and S.pop_corrections() == []


def test_remember_off_keeps_e4_silent_on_a_pass(tmp_path):
    S = _s(tmp_path, Reloc([OUT, IN]), remember=False)
    _click(S)
    cid = _cid(S)
    S.pop_feedback()
    _click(S, u=0.3, v=0.3, redo_of=cid)
    assert "VERIFIED" not in "\n".join(S.pop_feedback()) and S.pop_corrections() == []


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@needs_scene()
def test_server_puts_the_corrected_object_on_the_map(tmp_path, monkeypatch):
    import asyncio
    from mcp.types import CallToolResult
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_PART_NAMES": "object",
                 "SVH_AUDIT_ACT": "force", "SVH_AUDIT_NV_SEARCH": "1", "SVH_AUDIT_NO_CARRY": "1",
                 "SVH_AUDIT_GLOBAL_SEARCH": "1", "SVH_AUDIT_REMEMBER": "1"}.items():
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
    assert isinstance(r, CallToolResult) and "REJECTED" in r.content[0].text
    ok = asyncio.run(srv.call_tool("point_to_3d", {**click, "redo_of": "c1"}))
    text = ok.content[0].text
    assert "VERIFIED" in text and '"world"' in text
    world = json.loads(text[text.index("{"):])["world"]
    objs = [o for p in (tmp_path / "cogmap").rglob("map.json") for o in json.loads(p.read_text()).get("objects", [])]
    chair = [o for o in objs if o["id"] == "chair"]
    assert chair and chair[0]["world"] == world and "verified" in chair[0].get("note", "")


def test_harness_forwards_the_e5_switches(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from svh.harnesses import base as B
    for k, v in {"SVH_AUDIT": "1", "SVH_PROMPT_VARIANT": "E3", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0",
                 "SVH_AUDIT_ACT": "force", "SVH_AUDIT_NV_SEARCH": "1", "SVH_AUDIT_NO_CARRY": "1",
                 "SVH_AUDIT_GLOBAL_SEARCH": "1", "SVH_AUDIT_REMEMBER": "1"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3.8-27b",
                         condition_id="x", out_dir=tmp_path,
                         cfg={"geometry": {"recon_root": "data/vsi/recon"}, "cogmap": {"enabled": True}})
    item = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How far is the chair from the sofa?",
                           options=None, question_type="object_abs_distance")
    env = B.mcp_config_json(item.video_key, ac, item)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_GLOBAL_SEARCH"] == "1" and env["SVH_AUDIT_REMEMBER"] == "1"
