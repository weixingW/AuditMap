"""Without `target`, a click's audited name falls back to `name`, then `object` (underscores read as spaces), and a
later click naming the same object is the redo of its refused claim. A click with `target` is unchanged."""
import io
import json

from PIL import Image

from svh.audit.session import AuditSession

SOFA = [0.1, 0.1, 0.4, 0.5]


def _jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(b, format="JPEG")
    return b.getvalue()


class Reloc:
    def __init__(self, replies):
        self.replies = list(replies)
        self.asked = []

    def locate(self, jpeg, name):
        self.asked.append(name)
        return self.replies.pop(0)

    def pick_tile(self, png, name, n):
        return None


def _s(tmp_path, replies):
    (tmp_path / "reasoning").mkdir(parents=True)
    R = Reloc(replies)
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), R,
                     pixel_to_room=lambda t, u, v: ([round(u * 4, 3), round(v * 4, 3), 0.5], True),
                     frame_jpeg=lambda t: _jpeg(), mode="B", audit_values=False, act="force",
                     nv_search=False, keyframe_times=lambda: [0.0, 1.0, 2.0],
                     question="How long is the sofa?", no_carry=True)
    assert S.gate("video_info", {}) is None
    S.record("video_info", {}, {"duration_seconds": 30.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A living room.")
    return S, R


def _click(S, u, v, **names):
    args = {"timestamp": 5.0, "u": u, "v": v, **names}
    refused = S.gate("point_to_3d", args)
    if refused:
        return refused
    S.record("point_to_3d", args, {"world": [round(u * 4, 3), round(v * 4, 3), 0.5], "usable": True,
                                   "timestamp_used": 5.0}, [])
    return None


def _claims(S):
    rows = [json.loads(x) for x in S.ledger.path.read_text().splitlines()]
    return [r for r in rows if r.get("kind") == "claim" and r.get("type") == "identity"]


def test_a_click_named_only_on_the_map_is_audited(tmp_path):
    S, R = _s(tmp_path, [{"ok": True, "boxes": [SOFA], "raw": ""}])
    _click(S, 0.25, 0.3, object="sofa", name="gray sofa")
    assert R.asked == ["gray sofa"] and len(_claims(S)) == 1


def test_an_object_id_alone_is_read_as_words(tmp_path):
    S, R = _s(tmp_path, [{"ok": True, "boxes": [SOFA], "raw": ""}])
    _click(S, 0.25, 0.3, object="gray_sofa")
    assert R.asked == ["gray sofa"]


def test_naming_the_refused_object_again_is_its_redo(tmp_path):
    far = {"ok": True, "boxes": [[0.7, 0.7, 0.9, 0.9]], "raw": ""}
    S, R = _s(tmp_path, [far, {"ok": True, "boxes": [SOFA], "raw": ""}])
    _click(S, 0.25, 0.3, object="sofa", name="gray sofa")          # refused: the click is outside the box
    assert "REJECTED" in "\n".join(S.pop_feedback())
    assert _click(S, 0.25, 0.3, object="sofa") is None              # same object, no redo_of: not blocked
    claims = _claims(S)
    assert len({c["id"] for c in claims}) == 1                       # linked to the first claim, not a new one


def test_a_target_click_is_unchanged(tmp_path):
    far = {"ok": True, "boxes": [[0.7, 0.7, 0.9, 0.9]], "raw": ""}
    S, R = _s(tmp_path, [far])
    _click(S, 0.25, 0.3, target="sofa", object="couch", name="couch")
    assert R.asked == ["sofa"]
    S.pop_feedback()
    assert _click(S, 0.25, 0.3, target="sofa") is not None          # an explicit target still needs redo_of
