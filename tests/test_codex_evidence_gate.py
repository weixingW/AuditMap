"""Zero-evidence gate (SVH_NO_EVIDENCE_GATE=1): an answer given before any tool call is refused once."""
import json

from svh.harnesses import codex as C


def _ev(etype, itype, iid, **kw):
    return json.dumps({"type": etype, "item": {"type": itype, "id": iid, **kw}})


def test_tool_calls_are_counted_once_per_item():
    out = "\n".join([_ev("item.started", "mcp_tool_call", "a", tool="replay"),
                     _ev("item.completed", "mcp_tool_call", "a", tool="replay"),
                     _ev("item.completed", "mcp_tool_call", "b", tool="get_frame"),
                     _ev("item.completed", "agent_message", "c", text="FINAL ANSWER: B"),
                     "not json"])
    assert C.count_tool_calls(out) == 2
    assert C.count_tool_calls(_ev("item.completed", "agent_message", "c", text="FINAL ANSWER: B")) == 0


def test_gate_refuses_only_an_answer_with_no_tool_call():
    none = _ev("item.completed", "agent_message", "c", text="FINAL ANSWER: B")
    some = _ev("item.completed", "mcp_tool_call", "a", tool="replay") + "\n" + none
    assert C.needs_evidence(none, enabled=True, timed_out=False, exhausted=False)
    assert not C.needs_evidence(some, enabled=True, timed_out=False, exhausted=False)
    assert not C.needs_evidence(none, enabled=False, timed_out=False, exhausted=False)
    assert not C.needs_evidence(none, enabled=True, timed_out=True, exhausted=False)
    assert not C.needs_evidence(none, enabled=True, timed_out=False, exhausted=True)


def test_gate_is_off_unless_asked(monkeypatch):
    monkeypatch.delenv("SVH_NO_EVIDENCE_GATE", raising=False)
    assert not C.evidence_gate_enabled()
    monkeypatch.setenv("SVH_NO_EVIDENCE_GATE", "1")
    assert C.evidence_gate_enabled()


def test_refusal_names_nothing_about_the_item():
    p = C.NO_EVIDENCE_PROMPT.lower()
    assert "tool" in p and "final answer" in p
    for w in ("chair", "left", "metre", "option"):
        assert w not in p
