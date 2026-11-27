"""Ring search (SVH_AUDIT_NV_RINGS): a "not visible" object is searched within +-3 s, then 3-6 s away; if neither ring
shows it, it cannot be located."""
import io
import json

from PIL import Image

from svh.audit.mosaic import ring_times
from svh.audit.session import AuditSession


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


NV = {"ok": True, "not_visible": True, "raw": ""}
IN = {"ok": True, "boxes": [[0.1, 0.1, 0.5, 0.5]], "raw": ""}
FOUND = {"ok": True, "boxes": [[0.4, 0.4, 0.6, 0.6]], "raw": ""}
KF = [round(x * 1.5, 2) for x in range(0, 67)]            # keyframes every 1.5 s over 99 s


class Reloc:
    def __init__(self, replies, tiles=()):
        self.replies, self.tiles, self.grids = list(replies), list(tiles), []

    def locate(self, jpeg, name):
        return self.replies.pop(0) if self.replies else IN

    def pick_tile(self, png, name, n):
        self.grids.append(n)
        tile = self.tiles.pop(0) if self.tiles else None
        return {"tile": tile, "box": [0.45, 0.45, 0.55, 0.55]} if tile else None


def _s(tmp_path, reloc, rings=True):
    (tmp_path / "reasoning").mkdir(parents=True)
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), reloc,
                     pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                     frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, act="force",
                     nv_search=True, keyframe_times=lambda: KF,
                     question="How far is the chair from the door?", no_carry=True,
                     remember=True, map_all=True, rollback=True, nv_rings=rings)
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 99.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    return S


def _click(S, t=48.0, redo_of=None, u=0.2, v=0.2):
    args = {"timestamp": t, "u": u, "v": v, "target": "chair", **({"redo_of": redo_of} if redo_of else {})}
    assert S.gate("point_to_3d", args) is None
    return S.record("point_to_3d", args, {"world": [0.8, 0.8, 0.5], "usable": True, "timestamp_used": t}, [])


def _cid(S):
    return [c for c in S.ledger.claims.values() if c["type"] == "identity"][-1]["id"]


def _searches(S):
    return [json.loads(x) for x in S.ledger.path.read_text().splitlines()
            if json.loads(x).get("kind") in ("nv_search", "global_search")]


def test_rings_split_the_neighbourhood_at_3_s():
    r1, r2 = ring_times(KF, 48.0, 0.0, 3.0), ring_times(KF, 48.0, 3.0, 6.0)
    assert r1 and r2 and all(0 < abs(k - 48.0) <= 3.0 for k in r1) and all(3.0 < abs(k - 48.0) <= 6.0 for k in r2)
    assert 48.0 not in r1 and not set(r1) & set(r2)


def test_first_rejection_looks_within_3_s_and_second_between_3_and_6_s(tmp_path):
    R = Reloc([NV, FOUND, NV], tiles=["A", None])
    S = _s(tmp_path, R)
    f1 = S.pop_forced(_click(S))
    assert f1 and f1["boxes"] and abs(f1["t"] - 48.0) <= 3.0
    _click(S, t=f1["t"], redo_of=_cid(S))
    s = _searches(S)
    assert [x["kind"] for x in s] == ["nv_search", "nv_search"] and [x["ring"] for x in s] == [1, 2]
    assert all(0 < abs(t - 48.0) <= 3.0 for t in s[0]["tiles"])
    assert all(3.0 < abs(t - f1["t"]) <= 6.0 for t in s[1]["tiles"])


def test_neither_ring_shows_it_so_it_is_unresolvable_at_the_second_rejection(tmp_path):
    S = _s(tmp_path, Reloc([NV, NV], tiles=[]))
    S.pop_forced(_click(S))
    S.pop_feedback()
    f = S.pop_forced(_click(S, redo_of=_cid(S)))
    assert f and f.get("text_only")
    assert "CANNOT LOCATE the chair" in "\n".join(S.pop_feedback())
    assert "chair" in S.unlocatable and S._unresolved                    # the unresolved mark is carried


def test_a_ring_that_found_it_keeps_the_usual_third_chance(tmp_path):
    S = _s(tmp_path, Reloc([NV, FOUND, NV, NV], tiles=["A", None]))
    f1 = S.pop_forced(_click(S))
    cid = _cid(S)
    f2 = S.pop_forced(_click(S, t=f1["t"], redo_of=cid))
    assert f2 and not f2.get("text_only")                                 # ring 2 empty, but ring 1 had found it
    S.pop_feedback()
    f3 = S.pop_forced(_click(S, t=f1["t"], redo_of=cid))
    assert f3 and f3.get("text_only") and "CANNOT LOCATE" in "\n".join(S.pop_feedback())


def test_there_is_no_whole_video_search(tmp_path):
    S = _s(tmp_path, Reloc([NV, NV], tiles=[]))
    S.pop_forced(_click(S))
    S.pop_forced(_click(S, redo_of=_cid(S)))
    assert not any(x["kind"] == "global_search" for x in _searches(S))


def test_harness_forwards_the_ring_switch(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from svh.harnesses import base as B
    for k, v in {"SVH_AUDIT": "1", "SVH_PROMPT_VARIANT": "E3", "SVH_AUDIT_NV_RINGS": "1"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3.8-27b",
                         condition_id="x", out_dir=tmp_path,
                         cfg={"geometry": {"recon_root": "data/vsi/recon"}, "cogmap": {"enabled": True}})
    item = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How far is the chair from the sofa?",
                           options=None, question_type="object_abs_distance")
    env = B.mcp_config_json(item.video_key, ac, item)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_NV_RINGS"] == "1"
