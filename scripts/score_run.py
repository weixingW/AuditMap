#!/usr/bin/env python3
"""Score a run directory as in the paper.

Answers are the strict "FINAL ANSWER: ..." payload; --extraction shared also accepts a bare last-line letter or number.
Numerical questions use MRA, multiple choice exact match; questions without a usable answer score 0. VSI-style
benchmarks report the mean of task means (relative-direction levels averaged first); MindCube reports per-setting and
overall accuracy. No post-hoc calibration is applied.

  python scripts/score_run.py --manifest data/vsi/vsi-debiased2362.json --traces runs/<run>/traces
  python scripts/score_run.py --manifest data/mindcube/mc_tiny1050.json --idmap data/mindcube/mc_idmap.json \\
      --traces runs/<run>/traces
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from svh.bench.score import (NUMERICAL_TASKS, extract_final_answer, mean_relative_accuracy,  # noqa: E402
                             parse_choice, parse_number)

VSI_COLUMNS = [("Count", "object_counting"), ("Abs.D", "object_abs_distance"), ("Obj.S", "object_size_estimation"),
               ("Room", "room_size_estimation"), ("Rel.Dir", "object_rel_direction"), ("Rel.D", "object_rel_distance"),
               ("Order", "obj_appearance_order"), ("Route", "route_planning")]
BARE = re.compile(r'^\(?[A-Da-d][).\]]?$|^\(?[A-D][).\]]\s+\S.{0,60}$|^-?\d+(?:,\d{3})*(?:\.\d+)?\s*[a-zA-Z²³]{0,3}$')


def extract(text: str | None, shared: bool) -> str | None:
    ans = extract_final_answer(text or "")
    if ans is None and shared:
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        last = lines[-1].strip("*_`") if lines else ""
        if BARE.fullmatch(last):
            ans = last
    return ans


def score_answer(ans: str | None, item: dict) -> tuple[float, bool]:
    """(score, format_failure)."""
    if ans is None:
        return 0.0, True
    if item["question_type"] in NUMERICAL_TASKS:
        p, g = parse_number(str(ans)), parse_number(str(item["ground_truth"]))
        return (mean_relative_accuracy(p, g) if p is not None and g is not None else 0.0), p is None
    p = parse_choice(str(ans))
    g = parse_choice(str(item["ground_truth"])) or str(item["ground_truth"]).strip().upper()
    return (1.0 if p == g else 0.0), p is None


def load_answers(trace_dirs: list[str], ref: dict, shared: bool) -> dict[str, str | None]:
    """question id -> extracted answer; the first directory that has a clean trace for a question wins."""
    out: dict[str, str | None] = {}
    for d in trace_dirs:
        for f in sorted(glob.glob(str(Path(d) / "*__q*.json"))):
            try:
                e = json.loads(Path(f).read_text())
            except Exception:                                                # noqa: BLE001
                continue
            q = str(e.get("question_id"))
            if q in ref and q not in out and e.get("error") in (None, "", "None"):
                out[q] = extract(e.get("final_output"), shared)
    return out


def task_of(question_type: str) -> str:
    return "object_rel_direction" if question_type.startswith("object_rel_direction_") else question_type


def aggregate_vsi(scores: dict[str, float], ref: dict) -> dict:
    cols = {}
    present = {task_of(it["question_type"]) for it in ref.values()}
    for name, task in VSI_COLUMNS:
        if task not in present:
            continue
        if task == "object_rel_direction":
            levels = sorted({it["question_type"] for it in ref.values() if it["question_type"].startswith(task + "_")})
            means = []
            for lv in levels:
                v = [scores[q] for q, it in ref.items() if it["question_type"] == lv]
                means.append(sum(v) / len(v))
            cols[name] = sum(means) / len(means)
        else:
            v = [scores[q] for q, it in ref.items() if it["question_type"] == task]
            cols[name] = sum(v) / len(v)
    cols["Avg."] = sum(cols.values()) / len(cols)
    return cols


def aggregate_mindcube(scores: dict[str, float], idmap: dict) -> dict:
    cols = {}
    for setting in ("rotation", "among", "around"):
        v = [s for q, s in scores.items() if idmap[q]["setting"] == setting]
        if v:
            cols[setting.capitalize()] = sum(v) / len(v)
    cols["Overall"] = sum(scores.values()) / len(scores)
    return cols


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--traces", required=True, nargs="+", help="one or more trace directories; the first wins")
    ap.add_argument("--idmap", default="", help="MindCube id map with the setting of each question")
    ap.add_argument("--extraction", choices=["strict", "shared"], default="strict")
    ap.add_argument("--out", default="", help="optional JSON with per-question scores")
    args = ap.parse_args()

    ref = {str(it["id"]): it for it in json.loads(Path(args.manifest).read_text())["items"]}
    answers = load_answers(args.traces, ref, args.extraction == "shared")
    scores, fmt = {}, 0
    for q, item in ref.items():
        s, bad = score_answer(answers.get(q), item)
        scores[q], fmt = s, fmt + bad
    mindcube = all(it["dataset"] == "mindcube" for it in ref.values())
    if mindcube:
        if not args.idmap:
            sys.exit("MindCube scoring needs --idmap (written by prepare_mindcube.py)")
        cols = aggregate_mindcube(scores, json.loads(Path(args.idmap).read_text()))
    else:
        cols = aggregate_vsi(scores, ref)
    print(f"{len(answers)}/{len(ref)} questions with a trace; {fmt} scored 0 for a missing or unparsable answer")
    print("  ".join(f"{k} {100 * v:.1f}" for k, v in cols.items()))
    if args.out:
        Path(args.out).write_text(json.dumps({"columns": cols, "n_traces": len(answers), "n_questions": len(ref),
                                              "zero_scored": fmt, "per_question": scores}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
