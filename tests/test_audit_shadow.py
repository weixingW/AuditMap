"""Shadow audit (SVH_AUDIT_LIVE=0): every verdict is computed and ledgered, but nothing reaches the agent or the map."""
import asyncio
import json
from pathlib import Path

from vsi_data import needs_scene

ROOT = Path(__file__).resolve().parents[1]
RECON = ROOT / "data/vsi/recon/41069025.npz"
pytestmark = needs_scene()

E8 = {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_PART_NAMES": "object",
      "SVH_AUDIT_IDENTITY_CHECK": "box", "SVH_AUDIT_ACT": "force", "SVH_AUDIT_NV_SEARCH": "1",
      "SVH_AUDIT_NO_CARRY": "1", "SVH_AUDIT_REMEMBER": "1", "SVH_AUDIT_MAP_ALL": "1", "SVH_AUDIT_ROLLBACK": "1",
      "SVH_AUDIT_NV_RINGS": "1", "SVH_AUDIT_CLOSEST": "1", "SVH_QUESTION_TYPE": "object_counting"}


class Elsewhere:
    """The chair is in the top-left corner: a click at (0.5, 0.55) is not on it."""
    def locate(self, jpeg, name):
        return {"ok": True, "boxes": [[0.02, 0.02, 0.15, 0.15]], "u": 0.08, "v": 0.08, "raw": "stub"}


def _text(res):
    res = res[0] if isinstance(res, tuple) else res
    res = res.content if hasattr(res, "content") else res
    return "\n".join(getattr(b, "text", "") or "" for b in res)


def _server(monkeypatch, tmp_path, live: str):
    for k, v in {**E8, "SVH_AUDIT_LIVE": live}.items():
        monkeypatch.setenv(k, v)
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: Elsewhere())
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), "arkitscenes/41069025", "jpeg", recon_path=str(RECON),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="How many chairs are here?")
    call = lambda n, a: asyncio.run(srv.call_tool(n, a))
    call("video_info", {})
    call("describe_video", {"text": "A living room with chairs."})
    return call, tmp_path / "cogmap"


def _ledger(root):
    return [json.loads(l) for p in root.rglob("ledger.jsonl") for l in p.read_text().splitlines() if l.strip()]


def test_live_rejection_withholds_the_point(monkeypatch, tmp_path):
    call, _ = _server(monkeypatch, tmp_path, "1")
    t = _text(call("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.55, "target": "chair"}))
    assert "REJECTED" in t and '"world"' not in t


def test_shadow_rejection_still_returns_the_point_and_is_ledgered(monkeypatch, tmp_path):
    call, root = _server(monkeypatch, tmp_path, "0")
    t = _text(call("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.55, "target": "chair"}))
    assert '"world"' in t and "[audit]" not in t and "REJECTED" not in t
    assert any(r.get("kind") == "verdict" for r in _ledger(root))


def test_shadow_audit_writes_nothing_on_the_map_and_keeps_hand_written_positions(monkeypatch, tmp_path):
    call, root = _server(monkeypatch, tmp_path, "0")
    call("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.55, "target": "chair"})
    out = json.loads(_text(call("map_write", {"patch": {"objects": [{"id": "sofa", "name": "sofa",
                                                                       "world": [1.0, 2.0, 0.4]}]}})))
    assert out["ok"] and "positions_not_recorded" not in out
    m = json.loads(next(root.rglob("map.json")).read_text())
    assert [o["id"] for o in m["objects"]] == ["sofa"]
    assert not list(root.rglob("rollback.json"))
