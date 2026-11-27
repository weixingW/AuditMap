"""Reproducibility record embedded in every trajectory and run summary."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or None
    except Exception:
        return None


def git_commit(path: Path = REPO_ROOT) -> str | None:
    """Resolved HEAD sha, or None (an unborn branch makes `git rev-parse HEAD` echo "HEAD")."""
    out = _run(["git", "rev-parse", "HEAD"], cwd=path)
    if not out or not re.fullmatch(r"[0-9a-f]{40}", out):
        return None
    return out


def git_dirty(path: Path = REPO_ROOT) -> bool | None:
    status = _run(["git", "status", "--porcelain"], cwd=path)
    return None if status is None else bool(status)


def config_hash(config: dict[str, Any]) -> str:
    """Stable hash of the resolved config, so a changed condition is detectable."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class ModelRecord:
    id: str                       # exact model id actually sent
    access_path: str              # how the harness reached the model, e.g. "gateway->openai-compatible"
    provider: str = "openai-compatible"
    upstream: str | None = None   # the gateway's upstream base URL, when known
    context_window: int | None = None
    max_tokens: int | None = None
    thinking: str | None = None


@dataclass
class HarnessRecord:
    name: str
    version: str | None = None        # release tag or git commit
    repo_url: str | None = None
    install_method: str | None = None
    non_default_config: dict[str, Any] = field(default_factory=dict)
    effective_system_prompt: str | None = None   # verbatim, since harness system prompts are often fixed
    protocol: str | None = None       # e.g. openai-responses, anthropic-messages


@dataclass
class RunRecord:
    condition_id: str
    git_commit: str | None
    git_dirty: bool | None
    config_hash: str
    model: ModelRecord
    harness: HarnessRecord
    tool_version: str
    tools_available: list[str]
    prompt_version: str
    frames_max_long_edge: int
    budgets: dict[str, Any]
    benchmark: str
    subset: str                        # "vsi-dev" | "vsi-full"
    subset_seed: int | None
    timestamp: str                     # caller-supplied; scripts must not invent one
    environment: dict[str, Any] = field(default_factory=dict)
    deviations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def environment_snapshot() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cwd": os.getcwd(),
    }


# Protocol deviations that apply to every run, recorded in each trajectory.
STANDING_DEVIATIONS = [
    "The harness reaches the model only through the local gateway, so budgets, the forced "
    "final answer and token accounting are enforced there rather than self-reported by the "
    "harness.",
    "Codex runs with --dangerously-bypass-approvals-and-sandbox, because `codex exec` refuses "
    "every MCP tool call otherwise. Its native tools are withheld at the gateway, its shell "
    "features are disabled in its config, and outbound network is blocked through proxy "
    "variables; executed commands are recorded as code_exec steps.",
    "For a model in SVH_LOCAL_MODELS the output cap is SVH_LOCAL_MAX_TOKENS (default 16384) "
    "whatever model.max_tokens says, halved on a context-length refusal down to 1024.",
]
