"""Invisible audit (SVH_AUDIT_VISIBLE=0, experimental): no audit protocol in the prompt or the tool surface; the audit
speaks only when it finds a problem."""
import asyncio
import io
import json
from pathlib import Path

from PIL import Image

from svh.audit.session import AuditSession
from vsi_data import needs_scene

ROOT = Path(__file__).resolve().parents[1]


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


class Reloc:
    def __init__(self, replies):
        self.replies, self.asked = list(replies), []

    def locate(self, jpeg, name):
        self.asked.append(name)
        return self.replies.pop(0) if self.replies else {"ok": True, "boxes": [[0.2, 0.2, 0.8, 0.8]], "raw": ""}


OUT = {"ok": True, "boxes": [[0.6, 0.6, 0.9, 0.9]], "raw": ""}
IN = {"ok": True, "boxes": [[0.2, 0.2, 0.8, 0.8]], "raw": ""}


def _s(tmp_path, replies, act):
    (tmp_path / "reasoning").mkdir()
    return AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), Reloc(replies),
                        pixel_to_room=lambda t, u, v: ([u, v, 0.5], True), frame_jpeg=lambda t: _jpeg(),
                        mode="B", audit_values=False, visible=False, act=act)


def _click(S, u=0.5, v=0.5, obj="window", t=3.0):
    args = {"timestamp": t, "u": u, "v": v, "object": obj, "name": f"{obj} on the wall"}
    msg = S.gate("point_to_3d", args)
    if msg:
        return msg
    S.record("point_to_3d", args, {"world": [1, 1, 0.5], "usable": True, "timestamp_used": t},
             [{"frame_index": 90, "t": t}])
    return None


def test_no_opening_is_required_and_the_target_comes_from_the_object_argument(tmp_path):
    S = _s(tmp_path, [IN], "advise")
    assert S.gate("get_frame", {"timestamp": 1.0}) is None             # no video_info / describe gate
    assert _click(S) is None
    assert S.reloc.asked == ["window"]
    c = [c for c in S.ledger.claims.values() if c["type"] == "identity"][0]
    assert c["status"] == "cleared"


def test_advise_reports_a_wrong_click_in_plain_words_and_never_refuses(tmp_path):
    S = _s(tmp_path, [OUT], "advise")
    _click(S)
    fb = "\n".join(S.pop_feedback())
    assert "not on the window" in fb and "redo_of" not in fb and "target=" not in fb
    assert S.gate("birdseye_map", {}) is None and S.gate("standpoint_view", {}) is None


def test_block_holds_measurements_until_the_same_object_is_clicked_again(tmp_path):
    S = _s(tmp_path, [OUT, IN], "block")
    _click(S)
    msg = S.gate("birdseye_map", {})
    assert msg and "REFUSED" in msg and "redo_of" not in msg and "window" in msg
    assert S.gate("get_frame", {"timestamp": 3.0}) is None             # looking stays allowed
    assert _click(S, u=0.3, v=0.3) is None                              # a re-click needs no redo_of
    c = [c for c in S.ledger.claims.values() if c["type"] == "identity"]
    assert len(c) == 1 and c[0]["status"] == "cleared"
    assert S.gate("birdseye_map", {}) is None


def test_the_map_shows_no_audit_claims_when_invisible(tmp_path):
    S = _s(tmp_path, [OUT], "advise")
    _click(S)
    assert S.map_view_meta()["claims"] == []


VIDEO = "arkitscenes/41069025"


@needs_scene()
def test_server_tool_surface_has_no_audit_arguments(tmp_path, monkeypatch):
    monkeypatch.setenv("SVH_AUDIT", "1")
    monkeypatch.setenv("SVH_AUDIT_MODE", "B")
    monkeypatch.setenv("SVH_AUDIT_VALUES", "0")
    monkeypatch.setenv("SVH_AUDIT_VISIBLE", "0")
    monkeypatch.setenv("SVH_AUDIT_ACT", "advise")
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: Reloc([IN] * 5))
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), VIDEO, "jpeg",
                         recon_path=str(ROOT / "data/vsi/recon/41069025.npz"),
                         cogmap_root=str(tmp_path / "cogmap"), question_id="7", question="How many chairs?")
    tools = {t.name: t for t in asyncio.run(srv.list_tools())}
    assert not ({"describe_video", "audit_status", "submit_answer", "claim"} & set(tools))
    props = tools["point_to_3d"].inputSchema["properties"]
    assert "target" not in props and "redo_of" not in props
    r = asyncio.run(srv.call_tool("video_info", {}))
    r = r[0] if isinstance(r, tuple) else r
    text = "\n".join(b.text for b in r if getattr(b, "text", None))
    assert json.loads(text)["n_frames"] > 0                           # plain metadata, not a mosaic
    r = asyncio.run(srv.call_tool("get_frame", {"timestamp": 1.0}))
    r = r[0] if isinstance(r, tuple) else r
    assert "[result r" not in "\n".join(b.text for b in r if getattr(b, "text", None))


class PercReloc:
    def locate(self, jpeg, name):
        return ({"ok": True, "boxes": [[0.6, 0.6, 0.9, 0.9]], "raw": ""} if "tv" in name
                else {"ok": True, "not_visible": True, "raw": ""})


class Perceiver:
    def __init__(self, claims):
        self.claims = claims

    def extract(self, text):
        return list(self.claims)


def test_only_high_precision_reasoning_failures_are_reported(tmp_path):
    """With perception_feedback='outside', a pixel outside the object's box is reported and 'not visible' is not."""
    (tmp_path / "reasoning").mkdir()
    claims = [{"type": "object_at_time", "object": "tv", "time": 30.0, "uv": [0.2, 0.2], "span": "the TV at (0.2,0.2)"},
              {"type": "object_at_time", "object": "lamp", "time": 30.0, "uv": None, "span": "a lamp at 30 s"}]
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), PercReloc(),
                     pixel_to_room=lambda t, u, v: ([u, v, 0.5], True), frame_jpeg=lambda t: _jpeg(),
                     mode="B", audit_values=False, visible=False, act="advise", perceiver=Perceiver(claims),
                     perception_feedback="outside")
    S.gate("get_frame", {"timestamp": 30.0})                          # the first turn has nothing to check
    S.record("get_frame", {"timestamp": 30.0}, {}, [{"frame_index": 900, "t": 30.0}])
    with (tmp_path / "reasoning" / "codex-q1.jsonl").open("a") as fh:
        fh.write(json.dumps({"reasoning": "first look", "text": ""}) + "\n")
        fh.write(json.dumps({"reasoning": "the TV at (0.2,0.2) and a lamp at 30 s", "text": ""}) + "\n")
    S.gate("get_frame", {"timestamp": 31.0})
    fb = "\n".join(S.pop_feedback())
    assert "tv" in fb and "lamp" not in fb
    st = {c["name"]: c["status"] for c in S.ledger.claims.values() if c["type"] == "perception"}
    assert st == {"tv": "open", "lamp": "open"}


def test_invisible_feedback_names_no_internal_ids(tmp_path):
    """Feedback must not name ledger ids the agent never saw (e.g. 'r5', 'c13')."""
    (tmp_path / "reasoning").mkdir()
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), Reloc([IN]),
                     pixel_to_room=lambda t, u, v: ([u, v, 0.5], True), frame_jpeg=lambda t: _jpeg(),
                     mode="B", audit_values=False, visible=False, act="advise",
                     perceiver=Perceiver([{"type": "object_at_time", "object": "tv", "time": 3.0, "uv": [0.1, 0.1],
                                           "span": "the TV at (0.1,0.1)"}]),
                     perception_feedback="outside")
    args = {"timestamp": 3.0, "u": 0.5, "v": 0.5, "object": "chair"}
    S.gate("point_to_3d", args)
    S.record("point_to_3d", args, {"world": [1, 1, 0.5], "usable": False, "timestamp_used": 3.0}, [])
    with (tmp_path / "reasoning" / "codex-q1.jsonl").open("a") as fh:
        fh.write(json.dumps({"reasoning": "x", "text": ""}) + "\n")
        fh.write(json.dumps({"reasoning": "the TV at (0.1,0.1)", "text": ""}) + "\n")
    S.reloc = PercReloc()
    S.gate("get_frame", {"timestamp": 3.0})
    fb = "\n".join(S.pop_feedback())
    import re
    assert fb and not re.search(r"\b[rc]\d+\b", fb), fb
    assert "depth" in fb
