"""SVH_AUDIT_FIX: a failed click is fixed by relocating the object in the same frame and returning a verified 3D point;
only high-precision failures are reported."""
import io

from PIL import Image

from svh.audit.session import AuditSession


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


class Reloc:
    def __init__(self, reply):
        self.reply = reply

    def locate(self, jpeg, name):
        return self.reply


OUT = {"ok": True, "boxes": [[0.6, 0.6, 0.9, 0.9]], "raw": ""}
NV = {"ok": True, "not_visible": True, "raw": ""}


def _s(tmp_path, reply, depth_ok=lambda u, v: True):
    (tmp_path / "reasoning").mkdir()
    return AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), Reloc(reply),
                        pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], depth_ok(u, v)),
                        frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, visible=False, act="advise",
                        fix_points=True, report="precise")


def _click(S, usable=True):
    args = {"timestamp": 3.0, "u": 0.2, "v": 0.2, "object": "chair"}
    S.gate("point_to_3d", args)
    S.record("point_to_3d", args, {"world": [0.8, 0.8, 0.5], "usable": usable, "timestamp_used": 3.0}, [])
    return [c for c in S.ledger.claims.values() if c["type"] == "identity"][0]


def test_a_click_outside_the_box_is_fixed_to_a_verified_point(tmp_path):
    S = _s(tmp_path, OUT)
    c = _click(S)
    assert c["status"] == "fixed" and c["fixed_value"] == [3.0, 3.0, 0.5]          # box centre (0.75, 0.75)
    fb = "\n".join(S.pop_feedback())
    assert "[3.0, 3.0, 0.5]" in fb and "chair" in fb and "redo_of" not in fb


def test_a_no_depth_click_is_fixed_inside_the_object_box(tmp_path):
    S = _s(tmp_path, OUT)
    c = _click(S, usable=False)
    assert c["status"] == "fixed" and c["fixed_value"] == [3.0, 3.0, 0.5]
    assert "depth" in "\n".join(S.pop_feedback())


def test_the_fix_searches_for_a_pixel_with_depth(tmp_path):
    S = _s(tmp_path, OUT, depth_ok=lambda u, v: not (abs(u - 0.75) < 1e-6 and abs(v - 0.75) < 1e-6))
    c = _click(S)
    assert c["status"] == "fixed" and c["fixed_value"] != [3.0, 3.0, 0.5]


def test_not_visible_is_not_reported_in_precise_mode(tmp_path):
    S = _s(tmp_path, NV)
    _click(S)
    assert S.pop_feedback() == []
