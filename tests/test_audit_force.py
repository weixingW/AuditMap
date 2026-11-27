"""SVH_AUDIT_ACT=force: a high-precision failure rejects the click; the reply carries the checked frame with the click
and the checker's box drawn on it, and other measurements wait for a re-click."""
import asyncio
import io
import json
from pathlib import Path

from PIL import Image

from svh.audit.relocalize import draw_forced
from svh.audit.session import AuditSession
from vsi_data import needs_scene

ROOT = Path(__file__).resolve().parents[1]


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


class Reloc:
    def __init__(self, replies):
        self.replies = list(replies)

    def locate(self, jpeg, name):
        return self.replies.pop(0) if self.replies else IN


OUT = {"ok": True, "boxes": [[0.6, 0.6, 0.9, 0.9]], "raw": ""}
IN = {"ok": True, "boxes": [[0.1, 0.1, 0.5, 0.5]], "raw": ""}
NV = {"ok": True, "not_visible": True, "raw": ""}


def _s(tmp_path, replies):
    (tmp_path / "reasoning").mkdir()
    return AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), Reloc(replies),
                        pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                        frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, visible=False, act="force",
                        fix_points=True, report="precise")


def _click(S, usable=True, u=0.2, v=0.2):
    args = {"timestamp": 3.0, "u": u, "v": v, "object": "chair"}
    assert S.gate("point_to_3d", args) is None
    return S.record("point_to_3d", args, {"world": [0.8, 0.8, 0.5], "usable": usable, "timestamp_used": 3.0}, [])


def _claim(S):
    return [c for c in S.ledger.claims.values() if c["type"] == "identity"][0]


def test_an_outside_click_is_rejected_with_the_frame_to_look_at(tmp_path):
    S = _s(tmp_path, [OUT])
    rid = _click(S)
    f = S.pop_forced(rid)
    assert f and f["t"] == 3.0 and f["click"] == [0.2, 0.2] and f["boxes"] == [[0.6, 0.6, 0.9, 0.9]]
    fb = "\n".join(S.pop_feedback())
    assert "REJECTED" in fb and "no 3D point" in fb and "chair" in fb
    assert "[3.0, 3.0, 0.5]" not in fb                    # the auditor's point is not handed over
    assert _claim(S)["status"] == "pending" and S.pop_forced(rid) is None


def test_other_measurements_wait_until_the_object_is_clicked_again(tmp_path):
    S = _s(tmp_path, [OUT, IN])
    _click(S)
    msg = S.gate("birdseye_map", {})
    assert msg and "REFUSED" in msg and "chair" in msg
    assert S.gate("get_frame", {"timestamp": 3.0}) is None and S.gate("zoom", {}) is None
    rid = _click(S, u=0.3, v=0.3)                           # inside the box now
    assert S.pop_forced(rid) is None
    assert _claim(S)["status"] == "cleared" and S.gate("birdseye_map", {}) is None


def test_a_no_depth_click_is_rejected_too(tmp_path):
    S = _s(tmp_path, [OUT])
    rid = _click(S, usable=False)
    assert S.pop_forced(rid) and "depth" in "\n".join(S.pop_feedback())


def test_not_visible_neither_forces_nor_holds(tmp_path):
    S = _s(tmp_path, [NV])
    rid = _click(S)
    assert S.pop_forced(rid) is None and S.pop_feedback() == []
    assert S.gate("birdseye_map", {}) is None


def test_after_two_forced_redos_the_click_is_accepted_with_the_fixed_point(tmp_path):
    S = _s(tmp_path, [OUT, OUT, OUT])
    assert S.pop_forced(_click(S))
    S.pop_feedback()
    assert S.pop_forced(_click(S))
    S.pop_feedback()
    rid = _click(S)
    assert S.pop_forced(rid) is None
    assert "[3.0, 3.0, 0.5]" in "\n".join(S.pop_feedback())
    assert _claim(S)["status"] != "pending" and S.gate("birdseye_map", {}) is None


def test_draw_forced_marks_the_click_red_and_the_box_green():
    b = io.BytesIO()
    Image.new("RGB", (400, 300), (128, 128, 128)).save(b, format="JPEG")
    import numpy as np
    a = np.asarray(Image.open(io.BytesIO(draw_forced(b.getvalue(), (0.2, 0.2), [[0.6, 0.6, 0.9, 0.9]]))).convert("RGB"))
    r, g, bl = (a[..., i].astype(int) for i in range(3))
    assert ((r > 200) & (g < 80) & (bl < 80)).any() and ((g > 200) & (r < 80) & (bl < 80)).any()


VIDEO = "arkitscenes/41069025"


@needs_scene()
def test_server_returns_the_marked_frame_and_keeps_the_rejected_point_off_the_map(tmp_path, monkeypatch):
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_AUDIT_VISIBLE": "0",
                 "SVH_AUDIT_ACT": "force", "SVH_AUDIT_FIX": "1", "SVH_AUDIT_REPORT": "precise"}.items():
        monkeypatch.setenv(k, v)
    from mcp.types import CallToolResult
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    far = {"ok": True, "boxes": [[0.0, 0.0, 0.1, 0.1]], "raw": ""}
    near = {"ok": True, "boxes": [[0.4, 0.5, 0.6, 0.7]], "raw": ""}
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: Reloc([far, near]))
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), VIDEO, "jpeg",
                         recon_path=str(ROOT / "data/vsi/recon/41069025.npz"),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="How far is the chair?")
    r = asyncio.run(srv.call_tool("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.6, "object": "chair",
                                                  "name": "chair"}))
    assert isinstance(r, CallToolResult)
    kinds = [b.type for b in r.content]
    text = "\n".join(b.text for b in r.content if b.type == "text")
    assert "image" in kinds and "REJECTED" in text and '"world"' not in text
    # Codex prefers structured_content over content: a rejection must carry none or its frame never reaches the model
    assert r.structuredContent is None
    maps = list((tmp_path / "cogmap").rglob("map.json"))
    assert not maps or all("chair" not in [o["id"] for o in json.loads(p.read_text()).get("objects", [])]
                           for p in maps)
    ok = asyncio.run(srv.call_tool("point_to_3d", {"timestamp": 5.0, "u": 0.5, "v": 0.6, "object": "chair"}))
    # An accepted click keeps the plain reply: the same text, mirrored as {"result": text}.
    assert isinstance(ok, CallToolResult) and [b.type for b in ok.content] == ["text"]
    assert '"world"' in ok.content[0].text and ok.structuredContent == {"result": ok.content[0].text}
    tools = {t.name: t for t in asyncio.run(srv.list_tools())}
    assert set(tools["point_to_3d"].inputSchema["properties"]) == {"timestamp", "u", "v", "object", "name", "anchor"}
