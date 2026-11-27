"""Under the claim protocol (SVH_SKIP_DONE=1) a map is seeded only by the job that has just claimed its question, so a
second job on the same output directory cannot wipe a running episode's map."""
import importlib.util
import os
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_harness", ROOT / "scripts/run_harness.py")
RH = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RH)

ITEM = SimpleNamespace(id="7", question_type="object_counting", ground_truth="2")


class Mod:
    def __init__(self):
        self.ran = []

    def run_item(self, it, ac, rr):
        self.ran.append(it.id)
        return {"id": it.id, "score": 1.0}


def test_under_the_claim_protocol_maps_are_not_seeded_upfront(monkeypatch):
    monkeypatch.setenv("SVH_SKIP_DONE", "1")
    assert RH.lazy_seeding() is True
    monkeypatch.delenv("SVH_SKIP_DONE")
    assert RH.lazy_seeding() is False


def test_a_claimed_question_is_seeded_right_before_it_runs(monkeypatch, tmp_path):
    monkeypatch.setenv("SVH_SKIP_DONE", "1")
    ac = SimpleNamespace(out_dir=str(tmp_path / "r0"))
    order = []
    mod = Mod()
    mod.run_item = lambda it, ac, rr: order.append("run") or {"id": it.id}
    RH.run_or_skip(mod, ITEM, ac, {}, seed=lambda it: order.append("seed"))
    assert order == ["seed", "run"]


def test_a_question_another_job_is_running_is_neither_seeded_nor_run(monkeypatch, tmp_path):
    monkeypatch.setenv("SVH_SKIP_DONE", "1")
    ac = SimpleNamespace(out_dir=str(tmp_path / "r0"))
    claims = tmp_path / "r0" / ".claims"
    claims.mkdir(parents=True)
    (claims / "q7").write_text(f"otherhost 1 {time.time():.0f}\n")      # a live claim held by the other job
    seeded, mod = [], Mod()
    out = RH.run_or_skip(mod, ITEM, ac, {}, seed=lambda it: seeded.append(it.id))
    assert not seeded and not mod.ran and "skipped_running" in out["tags"]


def test_a_question_whose_map_cannot_be_seeded_is_reported_not_run(monkeypatch, tmp_path):
    monkeypatch.setenv("SVH_SKIP_DONE", "1")
    ac = SimpleNamespace(out_dir=str(tmp_path / "r0"))
    mod = Mod()

    def bad(it):
        raise RuntimeError("could not decode frame 0")
    out = RH.run_or_skip(mod, ITEM, ac, {}, seed=bad)
    assert not mod.ran and "unseedable" in out["tags"] and "could not decode" in str(out["error"])
    assert not (tmp_path / "r0" / ".claims" / "q7").exists()            # released, so a retry can take it
