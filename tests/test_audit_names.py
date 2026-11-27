"""The identity check looks for the whole object, not a part named in the target."""
import pytest

from svh.audit.names import checked_name


@pytest.mark.parametrize("name, want", [
    ("bed foot-right corner", "bed"),
    ("dishwasher top surface right", "dishwasher"),
    ("heater left end", "heater"),
    ("refrigerator north corner", "refrigerator"),
    ("left end of the sofa", "sofa"),
    ("top surface of dishwasher", "dishwasher"),
    ("the sofa's left arm", "sofa"),
    ("toilet back of tank", "toilet"),
    ("table top", "table"),
    ("power strip on bed", "power strip"),
    ("wooden table left of bed", "wooden table"),
    ("chair in front of the desk", "chair"),
])
def test_part_and_relation_phrases_reduce_to_the_object(name, want):
    assert checked_name(name) == want


@pytest.mark.parametrize("name", [
    "tv", "coffee maker", "left chair", "side table", "end table", "front door", "armchair",
    "night stand", "picture frames wall", "corner", "left tv shelf",
])
def test_whole_object_names_are_kept(name):
    assert checked_name(name) == name


def test_identity_check_sends_the_object_name_and_records_both(tmp_path):
    from svh.audit.session import AuditSession

    asked = []

    class Reloc:
        def locate(self, jpeg, name):
            asked.append(name)
            return {"ok": True, "boxes": [[0.2, 0.2, 0.8, 0.8]], "raw": ""}

    (tmp_path / "reasoning").mkdir()
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), Reloc(),
                     pixel_to_room=lambda t, u, v: ([u, v, 0.5], True), frame_jpeg=lambda t: b"jpeg",
                     mode="B", audit_values=False)
    S.gate("video_info", {})
    S.record("video_info", {}, {"duration_seconds": 30.0}, [], tiles={"r1.t0.0": {"frame_index": 0, "t": 0.0}})
    S.describe("A bedroom.")
    args = {"timestamp": 3.0, "u": 0.5, "v": 0.5, "target": "bed foot-right corner"}
    assert S.gate("point_to_3d", args) is None
    S.record("point_to_3d", args, {"world": [1, 1, 0.5], "usable": True, "timestamp_used": 3.0},
             [{"frame_index": 90, "t": 3.0}])
    assert asked == ["bed"]
    claim = [c for c in S.ledger.claims.values() if c["type"] == "identity"][0]
    assert claim["status"] == "cleared" and claim["name"] == "bed foot-right corner"
    ev = S.ledger.verdicts[claim["verdicts"][-1]]["evidence"]
    assert ev["name"] == "bed foot-right corner" and ev["checked_name"] == "bed"


def test_agent_object_ids_become_words_the_checker_can_look_for():
    from svh.audit.names import checked_name
    assert checked_name("dining_table") == "dining table"
    assert checked_name("chair2") == "chair"
    assert checked_name("stool_2") == "stool"
    assert checked_name("tv_br") == "tv"
    assert checked_name("tv_tl") == "tv"
    assert checked_name("door_left_of_tv") == "door"
    assert checked_name("sofa_far") == "sofa far"
    assert checked_name("table lamp") == "table lamp"
