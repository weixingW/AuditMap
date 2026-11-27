"""SVH_SKIP_DONE=1: each item checks for its trace and takes a claim right before it starts, so two jobs on the same
output directory do not re-run each other's questions."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("run_harness", Path(__file__).parents[1] / "scripts/run_harness.py")
RH = importlib.util.module_from_spec(spec)
sys.modules["run_harness"] = RH
spec.loader.exec_module(RH)


def test_an_item_with_a_trace_is_skipped_only_when_asked(tmp_path, monkeypatch):
    (tmp_path / "codex__run-s0-r0-codex__q7.json").write_text("{}")
    calls = []
    mod = SimpleNamespace(run_item=lambda it, ac, rr: calls.append(it.id) or {"id": it.id})
    it7 = SimpleNamespace(id=7, question_type="t", ground_truth="A")
    it8 = SimpleNamespace(id=8, question_type="t", ground_truth="B")
    ac = SimpleNamespace(out_dir=tmp_path)
    monkeypatch.delenv("SVH_SKIP_DONE", raising=False)
    RH.run_or_skip(mod, it7, ac, {})
    assert calls == [7]
    monkeypatch.setenv("SVH_SKIP_DONE", "1")
    r = RH.run_or_skip(mod, it7, ac, {})
    assert calls == [7] and "skipped_done" in r["tags"] and r["error"] is None
    RH.run_or_skip(mod, it8, ac, {})
    assert calls == [7, 8]


def test_an_item_another_job_is_running_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("SVH_SKIP_DONE", "1")
    it = SimpleNamespace(id=9, question_type="t", ground_truth="A")
    ac = SimpleNamespace(out_dir=tmp_path)
    seen = []

    def run_item(i, a, rr):
        seen.append(RH.run_or_skip(SimpleNamespace(run_item=lambda *x: {"id": 0}), it, ac, {}))   # the other job
        return {"id": i.id}
    RH.run_or_skip(SimpleNamespace(run_item=run_item), it, ac, {})
    assert "skipped_running" in seen[0]["tags"]


def test_a_stale_claim_does_not_block_the_item(tmp_path, monkeypatch):
    import os, time
    monkeypatch.setenv("SVH_SKIP_DONE", "1")
    (tmp_path / ".claims").mkdir()
    c = tmp_path / ".claims" / "q10"
    c.write_text("dead job")
    os.utime(c, (time.time() - 5 * 3600, time.time() - 5 * 3600))
    calls = []
    RH.run_or_skip(SimpleNamespace(run_item=lambda i, a, rr: calls.append(i.id) or {"id": i.id}),
                   SimpleNamespace(id=10, question_type="t", ground_truth="A"), SimpleNamespace(out_dir=tmp_path), {})
    assert calls == [10]
