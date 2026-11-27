"""VSI-Bench scoring, following the official definitions: exact-match accuracy for multiple choice, Mean Relative
Accuracy (MRA, thresholds 0.50..0.95) for numerical tasks.

The final message must end with `FINAL ANSWER: <answer>`; unparseable output scores 0 and is tagged FORMAT_FAILURE.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

# Match the official np.linspace(.5, .95, 10) exactly, including its floating-point values.
_MRA_STEP = (0.95 - 0.50) / 9
MRA_THETAS = [0.50 + index * _MRA_STEP for index in range(10)]
MRA_THETAS[-1] = 0.95
SCORING_PROTOCOL_VERSION = "vsi_official_mra_and_direction_macro_20261011_v2"

# Task-type names as in VSI-Bench test.jsonl.
NUMERICAL_TASKS = {
    "object_counting",
    "object_abs_distance",
    "object_size_estimation",
    "room_size_estimation",
}

MULTIPLE_CHOICE_TASKS = {
    "object_rel_distance",
    "object_rel_direction",            # pre-merged form
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "route_planning",
    "obj_appearance_order",
    # MindCube: letters A-D, options inline in the question.
    "mindcube",
}

# Relative direction is split into three difficulties; the headline averages over the eight merged task types.
_MERGE_MAP = {
    "object_rel_direction_easy": "object_rel_direction",
    "object_rel_direction_medium": "object_rel_direction",
    "object_rel_direction_hard": "object_rel_direction",
}


def merged_task_name(task_type: str) -> str:
    return _MERGE_MAP.get(task_type, task_type)

FORMAT_FAILURE = "FORMAT_FAILURE"
BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"

_FINAL_RE = re.compile(r"FINAL\s*ANSWER\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_final_answer(text: str) -> str | None:
    """Payload of the last `FINAL ANSWER:` line, or the whole reply if it is only a lone option letter or number."""
    if not text:
        return None
    matches = _FINAL_RE.findall(text)
    if matches:
        answer = matches[-1].strip()
        return answer.strip("*_`").strip() or None

    stripped = text.strip().strip("*_`").strip()
    if re.fullmatch(r"\(?[A-Da-d][).\]]?", stripped):
        return stripped
    if re.fullmatch(r"-?\d+(?:,\d{3})*(?:\.\d+)?\s*[a-zA-Z²³]{0,3}", stripped):
        return stripped
    return None


def parse_choice(answer: str) -> str | None:
    """Normalise a multiple-choice answer to a bare uppercase letter."""
    if not answer:
        return None
    m = re.search(r"\b([A-Da-d])\b", answer)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\(?([A-Da-d])[).\]]", answer.strip())
    return m.group(1).upper() if m else None


def parse_number(answer: str) -> float | None:
    if not answer:
        return None
    m = _NUM_RE.search(answer.replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def mean_relative_accuracy(pred: float, gt: float,
                           thetas: Iterable[float] = MRA_THETAS) -> float:
    """Official VSI-Bench MRA for a single numerical item."""
    thetas = list(thetas)
    if gt == 0:
        # Zero ground truth: exact agreement.
        return 1.0 if pred == 0 else 0.0
    rel_err = abs(pred - gt) / abs(gt)
    hits = sum(1 for t in thetas if rel_err <= (1.0 - t))
    return hits / len(thetas)


@dataclass
class ItemScore:
    question_id: str
    task_type: str
    score: float                      # in [0, 1]
    correct: bool                     # score == 1.0
    predicted: str | None
    ground_truth: str
    tags: list[str] = field(default_factory=list)


def score_item(question_id: str, task_type: str, raw_output: str,
               ground_truth: str, extra_tags: Iterable[str] = ()) -> ItemScore:
    """Score one trajectory's final output against ground truth."""
    tags = list(extra_tags)
    answer = extract_final_answer(raw_output)
    if answer is None:
        tags.append(FORMAT_FAILURE)
        return ItemScore(question_id, task_type, 0.0, False, None,
                         str(ground_truth), tags)

    if task_type in NUMERICAL_TASKS:
        pred = parse_number(answer)
        gt = parse_number(str(ground_truth))
        if pred is None or gt is None:
            tags.append(FORMAT_FAILURE)
            return ItemScore(question_id, task_type, 0.0, False, answer,
                             str(ground_truth), tags)
        s = mean_relative_accuracy(pred, gt)
        return ItemScore(question_id, task_type, s, s == 1.0, answer,
                         str(ground_truth), tags)

    if task_type in MULTIPLE_CHOICE_TASKS:
        pred = parse_choice(answer)
        gt = parse_choice(str(ground_truth)) or str(ground_truth).strip().upper()
        if pred is None:
            tags.append(FORMAT_FAILURE)
            return ItemScore(question_id, task_type, 0.0, False, answer,
                             str(ground_truth), tags)
        ok = pred == gt
        return ItemScore(question_id, task_type, 1.0 if ok else 0.0, ok, answer,
                         str(ground_truth), tags)

    raise ValueError(f"unknown VSI-Bench task_type: {task_type!r}")


def aggregate(scores: list[ItemScore]) -> dict:
    """Per-task means and the unweighted average over the eight merged task types (the headline)."""
    by_task: dict[str, list[float]] = {}
    by_merged: dict[str, list[float]] = {}
    for s in scores:
        by_task.setdefault(s.task_type, []).append(s.score)
        by_merged.setdefault(merged_task_name(s.task_type), []).append(s.score)

    per_task = {t: sum(v) / len(v) for t, v in sorted(by_task.items())}
    per_merged = {t: sum(v) / len(v) for t, v in sorted(by_merged.items())}
    direction_parts = [per_task[name] for name in _MERGE_MAP if name in per_task]
    if direction_parts:
        if "object_rel_direction" in per_task:
            raise ValueError("Cannot mix pre-merged and split relative-direction items")
        if len(direction_parts) != len(_MERGE_MAP):
            raise ValueError("Official direction macro requires all three difficulties")
        # Each difficulty counts equally, regardless of item count.
        per_merged["object_rel_direction"] = sum(direction_parts) / len(direction_parts)
    overall = sum(per_merged.values()) / len(per_merged) if per_merged else 0.0
    fmt_fail = sum(1 for s in scores if FORMAT_FAILURE in s.tags)
    budget_hit = sum(1 for s in scores if BUDGET_EXHAUSTED in s.tags)
    return {
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "n_items": len(scores),
        "overall_avg_over_tasks": overall,
        "per_task_merged": per_merged,
        "per_task": per_task,                       # rel_direction split by difficulty
        "per_task_n": {t: len(v) for t, v in sorted(by_task.items())},
        "format_failures": fmt_fail,
        "budget_exhausted": budget_hit,
    }
