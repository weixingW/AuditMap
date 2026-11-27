"""SVH_FORCE_FINAL (on by default): an episode that ends without an answer gets one more resume asking for one."""
from svh.harnesses import codex as C


def test_forced_final_only_when_enabled_and_still_unanswered():
    plan = "The crux is monitor vs. whiteboard order. Let me zoom into the office entry to settle that."
    assert C.needs_forced_final(plan, exhausted=False, timed_out=False, enabled=True)
    assert not C.needs_forced_final(plan, exhausted=False, timed_out=False, enabled=False)
    assert not C.needs_forced_final("... FINAL ANSWER: B", exhausted=False, timed_out=False, enabled=True)
    assert not C.needs_forced_final(plan, exhausted=True, timed_out=False, enabled=True)    # gateway forces it
    assert not C.needs_forced_final(plan, exhausted=False, timed_out=True, enabled=True)


def test_forced_final_prompt_asks_for_the_answer_line_and_no_tools():
    p = C.FORCE_FINAL_PROMPT
    assert "FINAL ANSWER:" in p and "Stop using tools" in p


def test_the_switch_is_on_by_default_and_can_be_turned_off(monkeypatch):
    monkeypatch.delenv("SVH_FORCE_FINAL", raising=False)
    assert C.forced_final_enabled() is True
    monkeypatch.setenv("SVH_FORCE_FINAL", "0")
    assert C.forced_final_enabled() is False
