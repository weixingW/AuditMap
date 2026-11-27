"""Per-question token ledger and budget enforcement.

Budgets live in the gateway so they are identical for every harness. Raw and cost-weighted totals are separate
ceilings because prompt caching barely changes the raw token count but sharply cuts cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# Relative to the base input price (Anthropic cache pricing).
CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.10

BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"

FORCED_ANSWER_INSTRUCTION = (
    "You have exhausted your investigation budget for this question. Do not call any "
    "further tools. Answer now using only the evidence you have already gathered. "
    "Your reply must end with exactly one line:\nFINAL ANSWER: <answer>"
)


class State(str, Enum):
    OPEN = "open"
    FORCING = "forcing"     # budget hit; one forced-answer call is permitted
    CLOSED = "closed"       # forced answer consumed


@dataclass
class Budgets:
    max_tool_calls: int = 50
    max_wall_clock_seconds: int = 1200
    max_raw_tokens: int = 400_000
    max_billed_equivalent_tokens: int = 150_000


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    # A subset of output_tokens, so excluded from the totals to avoid double-counting.
    thinking_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.thinking_tokens += other.thinking_tokens

    @property
    def raw_total(self) -> int:
        """Every token that crossed the wire, cache reads included."""
        return (self.input_tokens + self.output_tokens
                + self.cache_read_tokens + self.cache_write_tokens)

    @property
    def billed_equivalent(self) -> float:
        """Cost-weighted total in base-rate-token equivalents."""
        return (self.input_tokens + self.output_tokens
                + self.cache_write_tokens * CACHE_WRITE_MULTIPLIER
                + self.cache_read_tokens * CACHE_READ_MULTIPLIER)


@dataclass
class SessionLedger:
    """One question attempt by one harness."""
    session_id: str
    started_at: float                      # monotonic seconds
    budgets: Budgets = field(default_factory=Budgets)
    usage: Usage = field(default_factory=Usage)
    model_calls: int = 0
    tool_calls: int = 0
    state: State = State.OPEN
    tags: list[str] = field(default_factory=list)
    exhausted_reason: str | None = None
    # The forced final answer (JSON and raw SSE), replayed to any later request so a harness that
    # calls again after exhaustion gets its answer back instead of an error.
    forced_response: dict | None = None
    forced_sse: bytes | None = None
    forced_attempts: int = 0
    forced_error: str | None = None
    replays_served: int = 0
    # Per-call metadata; the adapter fetches it over HTTP at the end of a question.
    call_log: list[dict] = field(default_factory=list)

    def elapsed(self, now: float) -> float:
        return now - self.started_at

    def record_response(self, usage: Usage, tool_calls_in_response: int = 0) -> None:
        self.usage.add(usage)
        self.model_calls += 1
        self.tool_calls += tool_calls_in_response

    def over_budget(self, now: float) -> str | None:
        """Return the name of the first exceeded limit, or None."""
        b = self.budgets
        if self.tool_calls >= b.max_tool_calls:
            return f"max_tool_calls ({self.tool_calls}/{b.max_tool_calls})"
        if self.usage.raw_total >= b.max_raw_tokens:
            return f"max_raw_tokens ({self.usage.raw_total}/{b.max_raw_tokens})"
        if self.usage.billed_equivalent >= b.max_billed_equivalent_tokens:
            return (f"max_billed_equivalent_tokens "
                    f"({self.usage.billed_equivalent:.0f}/{b.max_billed_equivalent_tokens})")
        if self.elapsed(now) >= b.max_wall_clock_seconds:
            return f"max_wall_clock_seconds ({self.elapsed(now):.0f}/{b.max_wall_clock_seconds})"
        return None

    def admit(self, now: float) -> tuple[bool, bool, str | None]:
        """(allowed, force_answer, reason). The first over-budget call becomes the one forced final answer."""
        if self.state is State.CLOSED:
            return False, False, self.exhausted_reason or "closed"

        if self.state is State.FORCING:
            self.state = State.CLOSED
            return True, True, self.exhausted_reason

        reason = self.over_budget(now)
        if reason is None:
            return True, False, None

        self.exhausted_reason = reason
        if BUDGET_EXHAUSTED not in self.tags:
            self.tags.append(BUDGET_EXHAUSTED)
        self.state = State.CLOSED
        return True, True, reason

    def snapshot(self, now: float) -> dict:
        return {
            "session_id": self.session_id,
            "state": self.state.value,
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "elapsed_seconds": round(self.elapsed(now), 2),
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cache_read_tokens": self.usage.cache_read_tokens,
            "cache_write_tokens": self.usage.cache_write_tokens,
            "thinking_tokens": self.usage.thinking_tokens,
            "raw_total": self.usage.raw_total,
            "billed_equivalent": round(self.usage.billed_equivalent, 1),
            "tags": list(self.tags),
            "exhausted_reason": self.exhausted_reason,
            "forced_sse_captured": self.forced_sse is not None,
            "forced_sse_bytes": len(self.forced_sse) if self.forced_sse else 0,
            "forced_json_captured": self.forced_response is not None,
            "forced_attempts": self.forced_attempts,
            "forced_error": self.forced_error,
            "replays_served": self.replays_served,
            "call_log": list(self.call_log),
        }


class LedgerRegistry:
    """Ledgers keyed by session id (one session per question attempt)."""

    def __init__(self, budgets: Budgets | None = None) -> None:
        self._budgets = budgets or Budgets()
        self._ledgers: dict[str, SessionLedger] = {}

    def get_or_create(self, session_id: str, now: float) -> SessionLedger:
        led = self._ledgers.get(session_id)
        if led is None:
            led = SessionLedger(session_id=session_id, started_at=now,
                                budgets=self._budgets)
            self._ledgers[session_id] = led
        return led

    def get(self, session_id: str) -> SessionLedger | None:
        return self._ledgers.get(session_id)

    def reset(self, session_id: str) -> None:
        self._ledgers.pop(session_id, None)

    def all_snapshots(self, now: float) -> list[dict]:
        return [l.snapshot(now) for l in self._ledgers.values()]
