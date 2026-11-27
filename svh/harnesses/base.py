"""Shared machinery for the harness adapters: MCP config, prompts, gateway sessions, scoring and trajectories.

Per-question budgets use the gateway session path `/s/<session>/...`, since harnesses take a base URL but no custom header.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from ..audit import audit_session_name
from ..bench.score import BUDGET_EXHAUSTED, score_item
from ..prompt import (AGENT_PROMPT, PROMPT_VERSION, PROMPT_ADDENDA, format_question,
                      AGENT_PROMPT_VARIANT_E3, PROMPT_VERSION_VARIANT_E3,
                      AGENT_PROMPT_VARIANT_E3_NOMAP, PROMPT_VERSION_VARIANT_E3_NOMAP)
from ..trajectory import Step, Trajectory

ROOT = Path(__file__).resolve().parent.parent.parent

# The Codex CLI needs Node >= 22. SVH_NODE_BIN names a directory with a newer `node`, prepended to PATH for harness
# subprocesses only.
ENV_NODE_BIN = "SVH_NODE_BIN"


def harness_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a vendored harness CLI, with $SVH_NODE_BIN (if set) first on PATH."""
    env = dict(base if base is not None else os.environ)
    node_bin = (os.environ.get(ENV_NODE_BIN) or "").strip()
    if node_bin and Path(node_bin).is_dir():
        env["PATH"] = f"{node_bin}:{env.get('PATH', '')}"
    return env


@dataclass
class AdapterConfig:
    gateway: str
    video_root: str
    model: str
    condition_id: str
    out_dir: Path
    cfg: dict[str, Any]
    max_long_edge: int = 640
    image_format: str = "jpeg"
    replay_max: int = 32
    timeout_s: int = 3600
    # Per-episode MCP server environment overrides, applied last (workers share os.environ).
    mcp_env: dict = field(default_factory=dict)


def _recon_for(video_key: str, ac: AdapterConfig) -> str:
    """Cached reconstruction for this video, or "". The cache is flat: `scannet/scene0645_00` -> `scene0645_00.npz`."""
    root = (ac.cfg.get("geometry") or {}).get("recon_root") or ""
    if not root:
        return ""
    p = Path(root)
    if not p.is_absolute():
        p = ROOT / p
    cand = p / f"{video_key.split('/')[-1]}.npz"
    return str(cand) if cand.exists() else ""


def no_map() -> bool:
    """SVH_NO_MAP=1: the map-off ablation."""
    return os.environ.get("SVH_NO_MAP") == "1"


def no_map_audit_root(ac: AdapterConfig) -> Path:
    return Path(ac.out_dir).parent / "audit_nomap"


def _cogmap_env(video_key: str, ac: AdapterConfig, item=None) -> dict:
    """MCP server environment for cognitive-map mode, or {} if it is off.

    The item is an argument, not AdapterConfig state, because the config is shared across worker threads.
    """
    cm = ac.cfg.get("cogmap") or {}
    if no_map() and _recon_for(video_key, ac) and item is not None:
        # Map-off: the server still needs the question, and its audit ledger (where a rollback is written) must sit
        # where the gateway can be told about it.
        return {"SVH_QUESTION_ID": str(item.id), "SVH_QUESTION": str(item.question),
                "SVH_QUESTION_TYPE": str(getattr(item, "question_type", "") or ""),
                "SVH_QUESTION_OPTIONS": json.dumps(list(getattr(item, "options", None) or [])),
                **({"SVH_AUDIT_DIR": str(no_map_audit_root(ac))} if os.environ.get("SVH_AUDIT") == "1" else {})}
    if not cm.get("enabled") or not _recon_for(video_key, ac) or item is None:
        return {}
    return {"SVH_COGMAP": str(ROOT / (cm.get("root") or "data/vsi/cogmap")),
            "SVH_QUESTION_ID": str(item.id),
            "SVH_QUESTION": str(item.question),
            "SVH_QUESTION_TYPE": str(getattr(item, "question_type", "") or ""),
            "SVH_QUESTION_OPTIONS": json.dumps(list(getattr(item, "options", None) or []))}


def bootstrap_cogmap(item, ac: AdapterConfig, warm_from: str = "") -> dict | None:
    """Seed a fresh draft map with N evenly spaced keyframe anchors, so every question starts from the same draft."""
    cm = ac.cfg.get("cogmap") or {}
    recon = _recon_for(item.video_key, ac)
    if not cm.get("enabled") or not recon:
        return None
    from ..cogmap import CogMap, CogMapStore
    store = CogMapStore(root=ROOT / (cm.get("root") or "data/vsi/cogmap"),
                        video_key=item.video_key, question_id=str(item.id),
                        recon_path=recon, video_root=ac.video_root,
                        question=str(item.question))
    # Always re-seed: an edited map can look identical to a fresh draft on disk. `warm_from` inherits another
    # question's map and is for warm-start experiments only, never a scored condition.
    if store.json_path.exists():
        store.json_path.unlink()
    # Clear stale artifacts too.
    if not warm_from:
        import shutil as _sh
        _sh.rmtree(store.art, ignore_errors=True)
        for stale in store.dir.glob("zoom_*.png"):
            stale.unlink(missing_ok=True)

    if warm_from:
        src = store.dir.parent / f"q{warm_from}"
        if not (src / "map.json").exists():
            raise SystemExit(f"warm start: no map at {src}")
        import json as _json
        import shutil as _shutil
        _shutil.copytree(src / "artifacts", store.art, dirs_exist_ok=True)
        d = _json.loads((src / "map.json").read_text())
        # Retarget the map and its artifact paths to this question.
        d["question_id"] = str(item.id)
        d["question"] = str(item.question)
        for a in d.get("anchors") or []:
            for art in list((a.get("visual") or {}).values()) + list(a.get("extra") or []):
                art["path"] = str(store.art / Path(art["path"]).name)
        d["notes"] = ((d.get("notes") or "") +
                      f" [warm start: inherited from q{warm_from} of the same video]").strip()
        m = CogMap.from_dict(d)
        store.save(m)
        return {"anchors": len(m.anchors), "objects": len(m.objects),
                "warm_from": warm_from, "dir": str(store.dir)}

    n_anchors = int(cm.get("bootstrap_anchors") or 6)
    if os.environ.get("SVH_BOOTSTRAP_ANCHORS", "").strip().isdigit():
        # Overrides cogmap.bootstrap_anchors; 0 seeds none (with SVH_OVERVIEW_ANCHORS=1 the agent picks them).
        n_anchors = int(os.environ["SVH_BOOTSTRAP_ANCHORS"])
    dur = store.duration
    # Keep the last anchor strictly inside the video: rounding can push it past the duration or the last frame.
    last = max(0.0, dur - 0.05)
    patch = {"anchors": [
        {"id": f"a{i + 1}",
         "t": round(min(i * dur / max(1, n_anchors - 1), last), 2) if n_anchors > 1 else 0.0,
         "attach": ["keyframe"]}
        for i in range(n_anchors)]}
    m, _log = store.apply(patch, step=0)
    return {"anchors": len(m.anchors), "dir": str(store.dir)}


def mcp_config_json(video_key: str, ac: AdapterConfig, item=None) -> dict:
    """MCP server spec pinned to one video, passed in the server's environment so the agent never sees a path."""
    return {
        "mcpServers": {
            "svh-frames": {
                # Absolute interpreter path: harnesses spawn MCP servers with a PATH they control.
                "command": os.environ.get("SVH_PYTHON", sys.executable),
                "args": ["-m", "svh.tools.mcp_server"],
                "cwd": str(ROOT),
                "env": {
                    "SVH_VIDEO_KEY": video_key,
                    "SVH_VIDEO_ROOT": ac.video_root,
                    "SVH_MAX_LONG_EDGE": str(ac.max_long_edge),
                    "SVH_IMAGE_FORMAT": ac.image_format,
                    "SVH_REPLAY_MAX": str(ac.replay_max),
                    # Without a reconstruction the server exposes only the four frame tools.
                    **({"SVH_RECON": _recon_for(video_key, ac)}
                       if _recon_for(video_key, ac) else {}),
                    **_cogmap_env(video_key, ac, item),
                    # SVH_ROOMS=1: the room layer (svh/tools/rooms.py).
                    **({"SVH_ROOMS": "1"} if os.environ.get("SVH_ROOMS") == "1" else {}),
                    # SVH_MAP_FORCE=1: frames, one frame per replay and every tool result go on the map.
                    **({"SVH_MAP_FORCE": "1"} if os.environ.get("SVH_MAP_FORCE") == "1" else {}),
                    # SVH_OVERVIEW=1: video_info shows 64 frames in four mosaics for the opening inventory.
                    **({"SVH_OVERVIEW": "1"} if os.environ.get("SVH_OVERVIEW") == "1" else {}),
                    # SVH_OVERVIEW_ANCHORS=1: the opening anchors are overview tiles the agent picks.
                    **({"SVH_OVERVIEW_ANCHORS": "1"} if os.environ.get("SVH_OVERVIEW_ANCHORS") == "1" else {}),
                    # SVH_MAP_EDIT: verified clicks become registry objects; SVH_MAP_RECONCILE: the answer is checked
                    # once against the map; SVH_MAP_CAPTION: a one-line note per filed frame.
                    **{k: os.environ[k] for k in ("SVH_MAP_EDIT", "SVH_MAP_RECONCILE", "SVH_MAP_CAPTION", "SVH_MAP_CAPTION_MAX_TOKENS")
                       if os.environ.get(k)},
                    # SVH_CAMERA_TOOLS=1: multi-view camera tools (e.g. MindCube).
                    **({"SVH_CAMERA_TOOLS": "1"} if os.environ.get("SVH_CAMERA_TOOLS") == "1" else {}),
                    # Audit settings, and the gateway it calls for identity checks (SVH_AUDIT=1 only).
                    **({k: os.environ[k] for k in ("SVH_AUDIT", "SVH_AUDIT_DIR", "SVH_AUDIT_MODE",
                                                   "SVH_AUDIT_VALUES", "SVH_AUDIT_LIVE",
                                                   "SVH_AUDIT_PART_NAMES", "SVH_AUDIT_PERCEPTION",
                                                   "SVH_AUDIT_IDENTITY_CHECK", "SVH_AUDIT_PERCEPTION_HOLD",
                                                   "SVH_AUDIT_VISIBLE", "SVH_AUDIT_ACT",
                                                   "SVH_AUDIT_PERCEPTION_FEEDBACK", "SVH_AUDIT_FIX",
                                                   "SVH_AUDIT_REPORT", "SVH_AUDIT_FORCE_ON",
                                                   "SVH_AUDIT_NV_SEARCH", "SVH_AUDIT_NO_CARRY",
                                                   "SVH_AUDIT_GLOBAL_SEARCH", "SVH_AUDIT_REMEMBER",
                                                   "SVH_AUDIT_MAP_ALL", "SVH_AUDIT_ROLLBACK", "SVH_AUDIT_NV_RINGS", "SVH_AUDIT_CLOSEST",
                                                   "SVH_AUDIT_CHECKER_MAX_TOKENS",
                                                   "SVH_AUDIT_BOX_ORDER", "SVH_AUDIT_BOX_UNITS",
                                                   "SVH_AUDIT_CHECKER_MODEL", "SVH_AUDIT_CHECKER_PORT",
                                                   "SVH_AUDIT_NV_REFOCUS", "SVH_AUDIT_FIX_USABLE",
                                                   "SVH_AUDIT_WATCH_ACCEPT", "SVH_AUDIT_KEEP_SEARCHING",
                                                   "SVH_AUDIT_BIND", "SVH_AUDIT_DERIVE", "SVH_ROLLBACK_FORK",
                                                   "SVH_REASONING_DIR",
                                                   "SVH_AUDIT_SESSION")
                        if os.environ.get(k)}
                       if os.environ.get("SVH_AUDIT") == "1" else {}),
                    **({"SVH_AUDIT_GATEWAY": ac.gateway, "SVH_AUDIT_LLM_MODEL": ac.model}
                       if os.environ.get("SVH_AUDIT") == "1" else {}),
                    "PYTHONPATH": str(ROOT),
                    "PATH": os.environ.get("PATH", ""),
                    # Pin user site-packages to the real home: a harness may point HOME elsewhere.
                    "PYTHONUSERBASE": os.environ.get(
                        "PYTHONUSERBASE",
                        str(Path(os.path.expanduser("~")) / ".local")),
                    "HOME": os.path.expanduser("~"),
                    **ac.mcp_env,
                },
            }
        }
    }


FORK_FILES = ("rollback.json", "rollback_applied.json", "rollback_snapshot.json", "fork_state.pkl", "fork_map.json")


def fork_plan(item, ac: AdapterConfig, session: str):
    """(AdapterConfig, snapshot path) of the no-rollback branch of a rolled-back episode, or None (SVH_ROLLBACK_FORK=1).

    The branch writes to `<out_dir>nrb` and `<cogmap root>_nrb`, starting from the map and audit state saved at the
    rollback, with rollback off."""
    cm = ac.cfg.get("cogmap") or {}
    if not cm.get("enabled"):
        return None
    root = str(cm.get("root") or "data/vsi/cogmap")
    qdir = (Path(root) if Path(root).is_absolute() else ROOT / root) / Path(item.video_key).name / f"q{item.id}"
    try:
        applied = json.loads((qdir / "rollback_applied.json").read_text()).get("applied")
    except (OSError, ValueError):
        return None
    if not applied or not all((qdir / f).exists() for f in ("fork_state.pkl", "fork_map.json", "rollback_snapshot.json")):
        return None
    broot = root.rstrip("/") + "_nrb"
    bq = (Path(broot) if Path(broot).is_absolute() else ROOT / broot) / Path(item.video_key).name / f"q{item.id}"
    import shutil
    if bq.exists():
        shutil.rmtree(bq)
    shutil.copytree(qdir, bq, ignore=shutil.ignore_patterns(*FORK_FILES, "audit", "map.png", "map.html", "zoom_*"))
    (bq / "map.json").write_text((qdir / "fork_map.json").read_text())
    env = {"SVH_FORK_RESUME": str(qdir / "fork_state.pkl"), "SVH_AUDIT_ROLLBACK": "0", "SVH_ROLLBACK_FORK": "0",
           "SVH_AUDIT_SESSION": f"{session}-nrb"}
    if os.environ.get("SVH_AUDIT_DIR"):
        env["SVH_AUDIT_DIR"] = os.environ["SVH_AUDIT_DIR"].rstrip("/") + "_nrb"
    bac = replace(ac, out_dir=Path(str(ac.out_dir) + "nrb"), condition_id=f"{ac.condition_id}-nrb",
                  cfg={**ac.cfg, "cogmap": {**cm, "root": broot}}, mcp_env={**ac.mcp_env, **env})
    return bac, str(qdir / "rollback_snapshot.json")


def _addendum() -> str:
    """SVH_PROMPT_ADDENDUM texts (svh.prompt.PROMPT_ADDENDA), appended before the question; unknown names raise."""
    name = os.environ.get("SVH_PROMPT_ADDENDUM", "").strip()
    if not name:
        return ""
    names = [n.strip() for n in name.split(",") if n.strip()]          # comma-separated, in order
    bad = [n for n in names if n not in PROMPT_ADDENDA]
    if bad:
        raise ValueError(f"SVH_PROMPT_ADDENDUM={name!r}: {bad} not in {sorted(PROMPT_ADDENDA)}")
    return "".join(PROMPT_ADDENDA[n].strip() + "\n\n" for n in names)


# Prompt of a run with the cognitive map, by SVH_PROMPT_VARIANT; E3 is AuditMap.
_MAP_VARIANTS = {"E3": (AGENT_PROMPT_VARIANT_E3, PROMPT_VERSION_VARIANT_E3)}


def _variant() -> str:
    return os.environ.get("SVH_PROMPT_VARIANT", "").upper()


def _audit_mode_b() -> bool:
    return os.environ.get("SVH_AUDIT") == "1" and os.environ.get("SVH_AUDIT_MODE", "A") == "B"


def _check_map_variant() -> str:
    """SVH_PROMPT_VARIANT of a map run, checked against the audit settings its prompt assumes (else the gate deadlocks)."""
    pv = _variant()
    if pv not in _MAP_VARIANTS:
        raise ValueError(f"SVH_PROMPT_VARIANT={pv!r}: with the cognitive map the variant is E3 (AuditMap)")
    if pv == "E3":
        if not _audit_mode_b():
            raise ValueError(f"SVH_PROMPT_VARIANT={pv} needs SVH_AUDIT=1 and SVH_AUDIT_MODE=B")
        # The E3 prompt does not describe the perception audit or the marker check.
        if os.environ.get("SVH_AUDIT_PERCEPTION") == "1":
            raise ValueError(f"SVH_PROMPT_VARIANT={pv} and SVH_AUDIT_PERCEPTION="
                             f"{os.environ.get('SVH_AUDIT_PERCEPTION')} disagree")
        if (os.environ.get("SVH_AUDIT_IDENTITY_CHECK") == "box+marker"
                and os.environ.get("SVH_AUDIT_PERCEPTION_HOLD") == "outside"):
            raise ValueError(f"SVH_PROMPT_VARIANT={pv} cannot run with SVH_AUDIT_IDENTITY_CHECK=box+marker and "
                             f"SVH_AUDIT_PERCEPTION_HOLD=outside")
    return pv


def _check_no_map_variant() -> str:
    """SVH_NO_MAP=1 is defined for E3 only."""
    pv = _variant()
    if pv == "E3" and not _audit_mode_b():
        raise ValueError(f"SVH_PROMPT_VARIANT={pv} needs SVH_AUDIT=1 and SVH_AUDIT_MODE=B")
    if pv != "E3":
        raise ValueError(f"SVH_NO_MAP=1 is defined for SVH_PROMPT_VARIANT E3, not {pv!r}")
    return pv


_NEEDS_A_VARIANT = ("this video has a reconstruction: run it with the cognitive map (scripts/run_harness.py "
                    "--cogmap, SVH_PROMPT_VARIANT=E3) or with SVH_NO_MAP=1 and SVH_PROMPT_VARIANT=E3")


def question_prompt(item, ac: AdapterConfig | None = None) -> str:
    """The agent's prompt, the SVH_PROMPT_ADDENDUM texts, then the question.

    A video without a reconstruction gets the plain frame-tool prompt.
    """
    cm = bool(ac is not None and (ac.cfg.get("cogmap") or {}).get("enabled")
              and _recon_for(item.video_key, ac))
    geom = bool(ac is not None and _recon_for(item.video_key, ac))
    if no_map() and geom:
        _check_no_map_variant()
        head = AGENT_PROMPT_VARIANT_E3_NOMAP
        return head.strip() + "\n\n" + _addendum() + format_question(item.question, item.options, item.question_type)
    if cm:
        head = _MAP_VARIANTS[_check_map_variant()][0]
        return (head.strip() + "\n\n" + _addendum()
                + format_question(item.question, item.options, item.question_type))
    if geom:
        raise ValueError(_NEEDS_A_VARIANT)
    return (AGENT_PROMPT.strip() + "\n\n"
            + format_question(item.question, item.options, item.question_type))


def prompt_version_for(item, ac: AdapterConfig | None = None) -> str:
    v = _prompt_version_for(item, ac)
    name = os.environ.get("SVH_PROMPT_ADDENDUM", "").strip()
    cm = bool(ac is not None and ((ac.cfg.get("cogmap") or {}).get("enabled") or no_map())
              and _recon_for(item.video_key, ac))
    return f"{v}+{name}" if name and cm else v


def _prompt_version_for(item, ac: AdapterConfig | None = None) -> str:
    recon = bool(ac is not None and _recon_for(item.video_key, ac))
    if no_map() and recon:
        _check_no_map_variant()
        return PROMPT_VERSION_VARIANT_E3_NOMAP
    if recon and (ac.cfg.get("cogmap") or {}).get("enabled"):
        return _MAP_VARIANTS[_check_map_variant()][1]
    if recon:
        raise ValueError(_NEEDS_A_VARIANT)
    return PROMPT_VERSION


def new_trajectory(item, harness: str, ac: AdapterConfig,
                   tools: list[str], run_record: dict) -> Trajectory:
    return Trajectory(
        question_id=str(item.id), video_id=item.video_key,
        question_type=item.question_type, question=item.question,
        options=item.options,
        ground_truth=item.ground_truth, harness=harness, model=ac.model,
        condition_id=ac.condition_id, prompt_version=prompt_version_for(item, ac),
        tools_available=tools, run_record=run_record,
        started_at=datetime.now(timezone.utc).isoformat())


# The harness kill comes this long after the gateway's wall-clock budget, so the gateway's forced answer (and a
# generation in flight) can finish first.
FORCED_ANSWER_GRACE_S = 600


def harness_timeout_s(cfg: dict) -> int:
    return int(cfg["budgets"]["max_wall_clock_seconds"]) + FORCED_ANSWER_GRACE_S


def session_name(harness: str, item_id: Any) -> str:
    # URL path segment, unique per (harness, question).
    return f"{harness}-q{item_id}"


def reset_session(gateway: str, session: str) -> None:
    """Clear the ledgers of this session and its identity-checker session: one attempt, one budget."""
    for s in (session, audit_session_name(session)):
        try:
            httpx.post(f"{gateway}/sessions/{s}/reset", timeout=30)
        except Exception:                                              # noqa: BLE001
            pass


def register_cogmap(gateway: str, session: str, item, ac: AdapterConfig) -> str:
    """Tell the gateway which map belongs to this session (for the map text, the forced turn and rollbacks)."""
    cm = ac.cfg.get("cogmap") or {}
    if no_map() and os.environ.get("SVH_AUDIT") == "1" and _recon_for(item.video_key, ac):
        # Map-off: the gateway looks for a rollback beside the registered map path, so register the audit directory.
        try:
            httpx.post(f"{gateway}/sessions/{session}/cogmap",
                       json={"json": str(no_map_audit_root(ac) / f"q{item.id}" / "map.json")}, timeout=30)
        except Exception:                                              # noqa: BLE001
            pass
        return ""
    if not cm.get("enabled") or not _recon_for(item.video_key, ac):
        # Clear any earlier registration on this session id.
        try:
            httpx.post(f"{gateway}/sessions/{session}/cogmap", json={}, timeout=30)
        except Exception:                                              # noqa: BLE001
            pass
        return ""
    qdir = (ROOT / (cm.get("root") or "data/vsi/cogmap")
            / Path(item.video_key).name / f"q{item.id}")
    # map.json always (map text, rollbacks, the forced turn); map.png only when per-turn image injection is on.
    body: dict[str, str] = {"json": str(qdir / "map.json")}
    if cm.get("inject"):
        body["png"] = str(qdir / "map.png")
    try:
        httpx.post(f"{gateway}/sessions/{session}/cogmap", json=body, timeout=30)
    except Exception:                                                  # noqa: BLE001
        return ""
    return body.get("png", "")


def read_ledger(gateway: str, session: str) -> dict:
    try:
        r = httpx.get(f"{gateway}/sessions/{session}", timeout=30)
        return r.json() if r.status_code < 400 else {}
    except Exception:                                                  # noqa: BLE001
        return {}


def run_subprocess(cmd: list[str], env: dict[str, str], cwd: str,
                   timeout_s: int) -> tuple[int, str, str, bool]:
    """Run a harness to completion. Returns (rc, stdout, stderr, timed_out)."""
    try:
        p = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True,
                           timeout=timeout_s, stdin=subprocess.DEVNULL)
        return p.returncode, p.stdout, p.stderr, False
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        err = e.stderr or ""
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        if isinstance(err, bytes):
            err = err.decode(errors="replace")
        return -1, out, err, True


def finalise(traj: Trajectory, item, final_text: str | None, ledger: dict,
             timed_out: bool, ac: AdapterConfig, t0: float,
             error: str | None = None) -> dict:
    """Score, attach usage, tag, and persist. Shared by every adapter."""
    traj.final_output = final_text
    traj.usage = ledger or {}

    if timed_out:
        traj.tags = list(dict.fromkeys((traj.tags or []) + [BUDGET_EXHAUSTED]))
    # The gateway may itself have declared exhaustion before the harness gave up.
    for t in (ledger.get("tags") or []):
        if t not in (traj.tags or []):
            traj.tags.append(t)

    if final_text:
        sc = score_item(str(item.id), item.question_type, final_text,
                        item.ground_truth)
        traj.final_answer = sc.predicted
        traj.score = sc.score
        traj.correct = sc.correct
        for t in sc.tags:
            if t not in traj.tags:
                traj.tags.append(t)
    elif error is None:
        # Record it rather than let it look like a scored zero.
        error = "no final assistant message in harness transcript"

    traj.error = error
    traj.runtime_seconds = round(time.time() - t0, 2)
    traj.finished_at = datetime.now(timezone.utc).isoformat()
    traj.save(ac.out_dir)
    return {"id": item.id, "type": item.question_type, "score": traj.score,
            "tags": traj.tags, "error": traj.error, "answer": traj.final_answer,
            "gt": item.ground_truth, "usage": traj.usage,
            "runtime": traj.runtime_seconds,
            "n_tool_calls": traj.n_tool_calls,
            "n_visual_observations": traj.n_visual_observations}


def write_temp_json(obj: dict, suffix: str = ".json") -> str:
    fd, path = tempfile.mkstemp(suffix=suffix, prefix="svh-")
    with os.fdopen(fd, "w") as fh:
        json.dump(obj, fh)
    return path


__all__ = ["AdapterConfig", "Step", "Trajectory", "mcp_config_json",
           "question_prompt", "new_trajectory", "session_name", "reset_session",
           "read_ledger", "run_subprocess", "finalise", "write_temp_json", "ROOT"]
