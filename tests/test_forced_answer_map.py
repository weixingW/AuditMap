"""The forced turn must carry the cognitive map, and image eviction must not thrash the prompt cache."""
from __future__ import annotations

import json

from svh.cogmap.serialize import map_as_text
from svh.gateway.app import apply_forced_answer, evict_images

MAP = {
    "video_key": "arkitscenes/12345",
    "question_id": "42",
    "duration": 60.0,
    "question": "How far apart are the stool and the bed?",
    "anchors": [
        {"id": "a1", "t": 4.0, "label": "entry",
         "event": {"name": "entering the room", "description": "doorway on the left",
                   "objects": [], "notes": ""}, "visual": {}, "extra": []},
        {"id": "a2", "t": 46.0, "label": "",
         "event": {"name": "stool and bed together", "description": "both in one frame",
                   "objects": ["stool"], "notes": "clearest view"}, "visual": {}, "extra": []},
    ],
    "objects": [
        {"id": "stool", "name": "grey stool", "world": [2.23, 0.35, -0.33],
         "anchors": ["a2"], "note": "perforated seat, white legs"},
        {"id": "bed", "name": "double bed", "world": [-1.10, 0.40, 1.90],
         "anchors": ["a2"], "note": "far wall"},
        {"id": "chair_x", "name": "chair", "world": None, "anchors": [],
         "note": "backless, NOT counted as a chair"},
    ],
    "revisions": [{"step": 7, "target": "stool", "field_": "world",
                   "before": "[2.5, 0.3, -0.4]", "after": "[2.23, 0.35, -0.33]",
                   "reason": "re-probed after zoom"}],
    "notes": "two candidate stools ruled out",
    "writes": 5,
}


def test_map_as_text_carries_what_the_forced_turn_needs(tmp_path) -> None:
    p = tmp_path / "map.json"
    p.write_text(json.dumps(MAP))
    txt = map_as_text(p)

    # Ids, so the answer can cite something that exists.
    assert "stool" in txt and "bed" in txt
    # Coordinates, so a distance can be recomputed rather than recalled.
    assert "2.23" in txt and "-1.10" in txt
    # The precomputed distance: sqrt(3.33^2 + 0.05^2 + 2.23^2) = 4.005
    assert "4.00" in txt or "4.01" in txt
    # Notes, which is where exclusions live and where counting answers are decided. The rendered
    # map's object legend omits them.
    assert "NOT counted as a chair" in txt
    # Revisions: a judgement the agent already tested.
    assert "re-probed" in txt or "2.23" in txt
    assert "unmeasured" in txt          # chair_x has no coordinate and must say so


def test_map_as_text_never_raises_on_bad_input(tmp_path) -> None:
    assert map_as_text(tmp_path / "does_not_exist.json") == ""
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert map_as_text(bad) == ""
    # a broken map degrades to no map text rather than failing the forced turn


def test_forced_answer_includes_the_map_and_stays_valid() -> None:
    payload = {
        "model": "claude-opus-5",
        "tools": [{"name": "get_frame"}],
        "tool_choice": {"type": "auto"},
        "messages": [
            {"role": "user", "content": "How far apart are the stool and the bed?"},
            {"role": "assistant", "content": [{"type": "text", "text": "Looking now."}]},
            {"role": "user", "content": [{"type": "text", "text": "continue"}]},
        ],
    }
    txt = "OBJECT REGISTRY (2 entries):\n  stool: grey stool at (2.23, 0.35, -0.33)"
    out = apply_forced_answer(payload, map_text=txt)

    assert "tools" not in out and "tool_choice" not in out
    msgs = out["messages"]
    assert msgs[0]["role"] == "user", "conversation must open with a user turn"
    for a, b in zip(msgs, msgs[1:]):
        assert a["role"] != b["role"], "roles must alternate"
    assert msgs[-1]["role"] == "user", "the instruction must be the final user turn"
    for m in msgs:
        for block in m["content"]:
            assert block["type"] == "text", "the forced turn must stay text-only"

    last = msgs[-1]["content"][0]["text"]
    assert "stool: grey stool" in last, "the map did not reach the forced turn"
    # The map must come BEFORE the instruction, so the last thing read is the task.
    assert last.index("stool: grey stool") < last.rindex("FINAL ANSWER")


def test_forced_answer_without_a_map_is_unchanged() -> None:
    payload = {"messages": [{"role": "user", "content": "q?"}]}
    with_map = apply_forced_answer(dict(payload), map_text="")
    assert with_map["messages"][-1]["content"][0]["text"].count("FINAL ANSWER") >= 1
    assert "OBJECT REGISTRY" not in with_map["messages"][-1]["content"][0]["text"]


def _convo(n_turns: int) -> list[dict]:
    """A conversation with one image per assistant turn's following tool result."""
    msgs: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
    for i in range(n_turns):
        msgs.append({"role": "assistant",
                     "content": [{"type": "tool_use", "id": f"t{i}", "name": "get_frame",
                                  "input": {}}]})
        msgs.append({"role": "user",
                     "content": [{"type": "tool_result", "tool_use_id": f"t{i}",
                                  "content": [{"type": "image", "source": {"data": "x"}}]}]})
    return msgs


def test_eviction_boundary_is_stable_between_checkpoints() -> None:
    """The prefix must be byte-identical across consecutive turns, except once per chunk."""
    chunk, keep = 4, 1
    turns = range(2, 18)

    def boundary_moves(step: int) -> int:
        """How many times the eviction boundary shifts (each shift costs a full cache write)."""
        counts = [evict_images(_convo(n), keep, step)[1] for n in turns]
        return sum(1 for a, b in zip(counts, counts[1:]) if a != b)

    sliding = boundary_moves(1)
    chunked = boundary_moves(chunk)
    assert sliding == len(list(turns)) - 1, (
        f"sliding eviction should move every turn, got {sliding}")
    assert chunked * chunk <= sliding + chunk, (
        f"chunked eviction should move ~1/{chunk} as often "
        f"(chunked {chunked}, sliding {sliding})")
    assert chunked < sliding


def test_eviction_never_protects_fewer_turns_than_asked() -> None:
    """Quantising must round DOWN, so the protected window is never smaller than requested."""
    for n in range(2, 20):
        msgs = _convo(n)
        strict, n_strict = evict_images(msgs, 1, 1)
        chunked, n_chunked = evict_images(msgs, 1, 4)
        assert n_chunked <= n_strict, (
            f"chunked eviction evicted MORE than strict at n={n} "
            f"({n_chunked} > {n_strict}) -- it must never evict inside the protected window")


def test_chunk_one_evicts_every_turn() -> None:
    """chunk=1 moves the boundary every turn."""
    counts = [evict_images(_convo(n), 1, 1)[1] for n in range(2, 12)]
    assert counts == list(range(1, 11)), f"expected strictly increasing eviction, got {counts}"
