"""Trajectory logging: one JSON file per (harness, condition, question) attempt, written atomically."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class Step:
    """One agent action: tool name, args, a result summary and timing."""
    step: int
    kind: str                        # "tool_call" | "model_call" | "code_exec" | "note"
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    result_summary: str | None = None
    error: str | None = None
    retries: int = 0
    latency_ms: int | None = None
    # What the agent actually saw, for coverage metrics.
    frame_indices: list[int] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    clip_range: tuple[float, float] | None = None
    n_images_returned: int = 0
    reasoning: str | None = None     # the model's reasoning, verbatim, when the harness exposes it


@dataclass
class Trajectory:
    question_id: str
    video_id: str
    question_type: str
    question: str
    ground_truth: str
    harness: str
    model: str
    condition_id: str
    prompt_version: str
    options: list[str] | None = None      # MCQ choices, so the trajectory is self-describing
    tools_available: list[str] = field(default_factory=list)
    run_record: dict[str, Any] = field(default_factory=dict)   # provenance (svh/pinning.py)
    steps: list[Step] = field(default_factory=list)
    final_output: str | None = None       # raw last message, before parsing
    final_answer: str | None = None       # parsed FINAL ANSWER payload
    correct: bool | None = None
    score: float | None = None
    tags: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    runtime_seconds: float | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    raw_transcript: str | None = None     # path to the harness's unparsed transcript
    # Per-model-call metadata from the gateway (images evicted, dropped fields, tokens).
    gateway_calls: list[dict[str, Any]] = field(default_factory=list)

    # --- recording -----------------------------------------------------------------

    def add(self, step: Step) -> Step:
        step.step = len(self.steps) + 1
        self.steps.append(step)
        return step

    def note(self, text: str) -> Step:
        return self.add(Step(step=0, kind="note", result_summary=text))

    # --- derived metrics ------------------------------------------------------------

    @property
    def n_tool_calls(self) -> int:
        return sum(1 for s in self.steps if s.kind == "tool_call")

    @property
    def n_visual_observations(self) -> int:
        """Images actually returned to the model, not tool calls issued."""
        return sum(s.n_images_returned for s in self.steps)

    @property
    def unique_frame_indices(self) -> set[int]:
        out: set[int] = set()
        for s in self.steps:
            out.update(s.frame_indices)
        return out

    def coverage_fraction(self, duration_seconds: float, fps: float,
                          frame_window: float = 0.5) -> float:
        """Fraction of the video inspected: the union of +/- frame_window around each frame, plus clip ranges."""
        if duration_seconds <= 0:
            return 0.0
        spans: list[tuple[float, float]] = []
        for s in self.steps:
            for idx in s.frame_indices:
                t = idx / fps if fps else 0.0
                spans.append((t - frame_window, t + frame_window))
            for t in s.timestamps:
                spans.append((t - frame_window, t + frame_window))
            if s.clip_range:
                spans.append((s.clip_range[0], s.clip_range[1]))
        if not spans:
            return 0.0
        spans.sort()
        merged: list[list[float]] = [list(spans[0])]
        for a, b in spans[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        total = sum(min(b, duration_seconds) - max(a, 0.0) for a, b in merged)
        return max(0.0, min(1.0, total / duration_seconds))

    # --- persistence ---------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["metrics"] = {
            "n_steps": len(self.steps),
            "n_tool_calls": self.n_tool_calls,
            "n_visual_observations": self.n_visual_observations,
            "n_unique_frames": len(self.unique_frame_indices),
        }
        return d

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        safe = f"{self.harness}__{self.condition_id}__q{self.question_id}.json"
        target = directory / safe
        # Atomic, so a killed run leaves no truncated record.
        fd, tmp = tempfile.mkstemp(dir=str(directory), suffix=".partial")
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(self.to_dict(), fh, indent=1, default=str)
            os.replace(tmp, target)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return target


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())
