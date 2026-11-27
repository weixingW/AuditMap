"""Codex adapter: runs one question as one `codex exec` episode against the gateway.

Codex only speaks the OpenAI Responses protocol; the gateway translates it for the model server and filters the
offered tools down to the MCP frame namespace. Executed commands are recorded and screened for dataset access.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from .base import (AdapterConfig, Step, finalise, fork_plan, harness_env, mcp_config_json,
                   new_trajectory, question_prompt, read_ledger, register_cogmap, reset_session,
                   run_subprocess, session_name, ROOT)

HARNESS = "codex"
PROTOCOL = "openai-responses"

# Resumes for a thread that ended without a final answer. The prompts below are content-free: they name nothing
# about the item. Each resume re-sends the whole thread, so the count is kept small.
RESUME_MAX = 2
RESUME_PROMPT = (
    "Your last message ended without an answer. Continue from where you left off. "
    "If the evidence you already have is enough, answer now. If it is not, keep using the "
    "tools and then answer. Your reply must end with the line 'FINAL ANSWER: <answer>' and "
    "nothing after it.")

# One last resume asking for an answer when the resumes above still end without one (SVH_FORCE_FINAL=0 disables).
FORCE_FINAL_PROMPT = (
    "Stop using tools now. Using only the evidence you already have, give your best answer to the question. "
    "Reply with exactly one line, 'FINAL ANSWER: <answer>', and nothing else.")


# Zero-evidence gate (SVH_NO_EVIDENCE_GATE=1): an answer given without any tool call is refused once.
NO_EVIDENCE_PROMPT = (
    "Your answer was not accepted: you have not called any tool, so you have not seen the video, and any result you "
    "describe was imagined. Call the tools now to look at the video, then answer from what they return. Your reply "
    "must end with the line 'FINAL ANSWER: <answer>' and nothing after it.")


def evidence_gate_enabled() -> bool:
    return os.environ.get("SVH_NO_EVIDENCE_GATE", "0") == "1"


def count_tool_calls(stdout: str) -> int:
    """Distinct mcp_tool_call items in a Codex --json stream."""
    ids = set()
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:                                              # noqa: BLE001
            continue
        item = ev.get("item") or {}
        if str(ev.get("type") or "").startswith("item.") and item.get("type") == "mcp_tool_call":
            ids.add(str(item.get("id") or len(ids)))
    return len(ids)


def needs_evidence(stdout: str, enabled: bool, timed_out: bool, exhausted: bool) -> bool:
    return enabled and not timed_out and not exhausted and count_tool_calls(stdout) == 0


def forced_final_enabled() -> bool:
    return os.environ.get("SVH_FORCE_FINAL", "1") != "0"


def needs_forced_final(last_text: str, exhausted: bool, timed_out: bool, enabled: bool) -> bool:
    """Still no answer after the resumes, and not cut off by the budget (the gateway forces one) or the clock."""
    return enabled and not timed_out and not exhausted and "FINAL ANSWER" not in (last_text or "").upper()


VENDORED_CLI = ROOT / "vendor/node_modules/.bin/codex"

# Withheld by the gateway: Codex ignores tool-disabling config keys.
DENIED_TOOLS = ["exec_command", "write_stdin", "view_image", "web_search",
                "multi_agent_v1", "update_plan", "request_user_input",
                "list_mcp_resources", "list_mcp_resource_templates",
                "read_mcp_resource", "get_goal", "create_goal", "update_goal"]
RESIDUAL_CAPABILITIES: list[str] = []


def cli_path() -> Path:
    if VENDORED_CLI.exists():
        return VENDORED_CLI
    raise FileNotFoundError(
        f"codex not vendored at {VENDORED_CLI}. Install with:\n"
        f"  npm install --prefix {ROOT}/vendor @openai/codex@0.149.1")


def harness_version() -> str:
    try:
        rc, out, _, _ = run_subprocess([str(cli_path()), "--version"], harness_env(),
                                       str(ROOT), 60)
        return out.strip() or "unknown"
    except Exception:                                                  # noqa: BLE001
        return "unknown"


# TOML basic-string escapes; questions can contain newlines and other control characters.
_TOML_ESCAPES = {
    "\\": "\\\\", '"': '\\"',
    "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r",
}


def _toml_str(s: str) -> str:
    out = []
    for ch in str(s):
        if ch in _TOML_ESCAPES:
            out.append(_TOML_ESCAPES[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _free_port() -> int:
    """An unused loopback port (racy, but claimed immediately)."""
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def start_frames_http(video_key: str, ac: AdapterConfig, item, timeout_s: float = 90.0
                      ) -> tuple[subprocess.Popen | None, str]:
    """Start the frames MCP server over streamable HTTP and wait for it; returns (process, url).

    Codex does not wait for MCP tool discovery, so the server must answer before Codex starts. Readiness is an MCP
    `initialize` round trip, since the socket listens before the tool registry is built.
    """
    spec = mcp_config_json(video_key, ac, item)["mcpServers"]["svh-frames"]
    port = _free_port()
    env = dict(spec["env"])
    env["SVH_MCP_HTTP_PORT"] = str(port)
    env.setdefault("SVH_MCP_HTTP_HOST", "127.0.0.1")
    proc = subprocess.Popen([spec["command"], *spec["args"]], cwd=spec["cwd"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/mcp"
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                       "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                                  "clientInfo": {"name": "svh", "version": "1"}}})
    headers = {"Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:                    # died on startup
            return None, ""
        try:
            r = httpx.post(url, content=body, headers=headers, timeout=10)
            if r.status_code < 400:
                return proc, url
        except Exception:                                              # noqa: BLE001
            pass
        time.sleep(0.25)
    proc.terminate()
    return None, ""


_CREDENTIAL_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "PROFILE")


def scrub_credentials(env: dict[str, str]) -> dict[str, str]:
    """Drop, in place, every variable that looks like a credential: the agent can run commands.

    SVH_* variables are kept; SVH_GATEWAY_KEY is a placeholder Codex requires and the gateway never checks."""
    for k in [k for k in env if not k.startswith("SVH_") and any(m in k.upper() for m in _CREDENTIAL_MARKERS)]:
        env.pop(k, None)
    return env


def write_codex_config(codex_home: Path, session: str, gateway: str,
                       video_key: str, ac: AdapterConfig, item=None,
                       frames_url: str = "") -> Path:
    """Write a per-item $CODEX_HOME/config.toml (nested tables do not survive `-c key=value` overrides).

    `frames_url` points at an already-running frames server (see `start_frames_http`); a stdio server can lose the
    race with Codex's first turn. Without a url, a stdio block is written.
    """
    spec = mcp_config_json(video_key, ac, item)["mcpServers"]["svh-frames"]
    env_lines = "\n".join(f"{k} = {_toml_str(v)}" for k, v in spec["env"].items())

    # `default_tools_approval_mode` does not override `codex exec`'s forced approval policy; only the CLI bypass
    # flag does (see run_item).
    if frames_url:
        frames_block = f"""[mcp_servers.svh_frames]
url = {_toml_str(frames_url)}
tool_timeout_sec = 300
default_tools_approval_mode = "auto"
"""
    else:
        frames_block = f"""[mcp_servers.svh_frames]
command = {_toml_str(spec["command"])}
args = {json.dumps(spec["args"])}
cwd = {_toml_str(spec["cwd"])}
# `_ms`: this Codex build ignores `startup_timeout_sec`.
startup_timeout_ms = 60000
tool_timeout_sec = 300
default_tools_approval_mode = "auto"

[mcp_servers.svh_frames.env]
{env_lines}"""
    base = f"{gateway}/s/{session}/openai/v1"
    toml = f"""\
# Generated per question by svh; do not edit.
model = {_toml_str(ac.model)}
model_provider = "svhgw"
# Not "never": in Codex that rejects every MCP tool call.
approval_policy = "on-request"
sandbox_mode = "read-only"

# Codex still executes native tool calls the gateway withheld, so disable them here.
[features]
shell_tool = false
unified_exec = false

[model_providers.svhgw]
name = "SVH Gateway"
base_url = {_toml_str(base)}
env_key = "SVH_GATEWAY_KEY"
wire_api = "responses"
# The gateway sends no bytes while the model thinks, which can take minutes.
stream_idle_timeout_ms = 900000
request_max_retries = 2
stream_max_retries = 2

{frames_block}
"""
    codex_home.mkdir(parents=True, exist_ok=True)
    path = codex_home / "config.toml"
    path.write_text(toml)
    return path


def parse_jsonl(stdout: str, traj) -> None:
    """Turn Codex's `--json` event stream (`item.started` / `item.completed` events) into trajectory Steps."""
    seen: dict[str, Step] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:                                              # noqa: BLE001
            continue

        etype = str(ev.get("type") or "")
        if not etype.startswith("item."):
            if etype == "turn.failed" or "error" in etype:
                traj.note(f"codex {etype}: {json.dumps(ev)[:200]}")
            continue

        item = ev.get("item") or {}
        itype = str(item.get("type") or "")
        iid = str(item.get("id") or "")

        if itype == "mcp_tool_call":
            st = seen.get(iid)
            if st is None:
                st = traj.add(Step(step=0, kind="tool_call",
                                   tool=str(item.get("tool") or "tool"),
                                   arguments=item.get("arguments") or {}))
                seen[iid] = st
            if etype == "item.completed":
                err = item.get("error")
                if err:
                    st.error = str(err.get("message") if isinstance(err, dict) else err)[:300]
                text, n_img = _summarise_result(item.get("result"))
                st.result_summary = text[:400] or None
                st.n_images_returned = n_img
                st.frame_indices = _frame_indices_from(text)

        elif itype in ("command_execution", "local_shell_call"):
            # In Codex's code mode the frame tools are reached by writing code; flag commands that reach further.
            if etype == "item.started":
                command = str(item.get("command"))[:300]
                traj.add(Step(step=0, kind="code_exec",
                              arguments={"command": command},
                              result_summary="code executed"))
                if _looks_like_dataset_access(command):
                    traj.note(f"POSSIBLE DATASET ACCESS: {command}")


def final_message_from_jsonl(stdout: str) -> str | None:
    """Last `agent_message` item, preferring one that carries the answer contract."""
    msgs = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:                                              # noqa: BLE001
            continue
        item = ev.get("item") or {}
        if (str(ev.get("type")) == "item.completed"
                and str(item.get("type")) == "agent_message"):
            t = (item.get("text") or "").strip()
            if t:
                msgs.append(t)
    if not msgs:
        return None
    for m in reversed(msgs):
        if "FINAL ANSWER" in m.upper():
            return m
    return msgs[-1]


def _summarise_result(res: Any) -> tuple[str, int]:
    """(text, image count) of an MCP tool result; in code mode the result arrives as a JSON string."""
    n_img, parts = 0, []
    content = None
    if isinstance(res, str) and res.lstrip().startswith("{"):
        try:
            res = json.loads(res)
        except Exception:                                              # noqa: BLE001
            pass
    if isinstance(res, dict):
        content = res.get("content") or (res.get("Ok") or {}).get("content")
    if isinstance(content, list):
        for c in content:
            if not isinstance(c, dict):
                continue
            t = c.get("type")
            if t == "image":
                n_img += 1
            elif t == "text":
                parts.append(c.get("text") or "")
    elif isinstance(res, str):
        parts.append(res[:400])
    return "\n".join(parts), n_img


def _frame_indices_from(text: str) -> list[int]:
    import re
    return [int(m) for m in re.findall(r"frame_index=(\d+)", text or "")][:64]


# Substrings of a command that could reach benchmark data or ground-truth labels.
_DATASET_MARKERS = ("data/vsi", "vsi-", "test.jsonl", "manifest", "trajectories", ".mp4")


def _looks_like_dataset_access(command: str) -> bool:
    c = (command or "").lower()
    return any(m in c for m in _DATASET_MARKERS)


def run_item(item, ac: AdapterConfig, run_record: dict, _branch: str | None = None) -> dict[str, Any]:
    """One episode. With SVH_ROLLBACK_FORK=1, a rolled-back episode is followed by its replayed no-rollback branch
    (`_branch`: the gateway snapshot; see base.fork_plan), recorded in its own out_dir."""
    traj = new_trajectory(item, HARNESS, ac,
                          ["video_info", "replay", "get_frame", "zoom"], run_record)
    t0 = time.time()
    session = session_name(HARNESS, item.id) + ("-nrb" if _branch else "")
    reset_session(ac.gateway, session)
    register_cogmap(ac.gateway, session, item, ac)
    if _branch:
        import httpx
        r = httpx.post(f"{ac.gateway}/sessions/{session}/branch", json={"snapshot": _branch}, timeout=120)
        r.raise_for_status()
        traj.tags.append("rollback_fork_branch")

    # Empty scratch cwd. Not under /tmp: Codex refuses to create its helper binaries in a temporary dir and exits.
    scratch = ROOT / ".codexhome"
    scratch.mkdir(parents=True, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="svh-codex-", dir=str(scratch))
    last_msg = Path(workdir) / "last_message.txt"

    env = harness_env()
    # Codex requires its provider's env_key; the gateway does not check it.
    env["SVH_GATEWAY_KEY"] = "svh-gateway-local"
    env["CODEX_HOME"] = workdir
    scrub_credentials(env)

    # Block external network: the bypass flag enables it, so every proxy points at a dead local port, with
    # localhost exempt for the gateway and MCP server.
    dead_proxy = "http://127.0.0.1:1"
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                "ALL_PROXY", "all_proxy", "ftp_proxy", "FTP_PROXY"):
        env[var] = dead_proxy
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = env["NO_PROXY"]

    # Start the frames server before Codex; on failure fall back to the stdio block.
    frames_proc, frames_url = start_frames_http(item.video_key, ac, item)
    if not frames_url:
        frames_url = ""
    write_codex_config(Path(workdir), session, ac.gateway, item.video_key, ac, item,
                       frames_url=frames_url)

    # --dangerously-bypass-approvals-and-sandbox is required (svh.pinning.STANDING_DEVIATIONS): `codex exec` forces
    # approval_policy=never, under which every MCP tool call is refused. It also removes filesystem sandboxing, so
    # the shell features are disabled in the config and every executed command is recorded and screened.
    cmd = [str(cli_path()), "exec",
           "--json",
           "-o", str(last_msg),
           "-m", ac.model,
           "-s", "read-only",
           "--dangerously-bypass-approvals-and-sandbox",
           "--skip-git-repo-check",
           "-C", workdir,
           question_prompt(item, ac)]

    try:
        rc, out, err, timed_out = run_subprocess(cmd, env, workdir, ac.timeout_s)

        # `codex exec` ends the episode on any assistant message without a tool call, so a message that only
        # narrates the next step is resumed rather than taken as the answer. Budgets still bind.
        if not _branch and needs_evidence(out, evidence_gate_enabled(), timed_out,
                          bool((read_ledger(ac.gateway, session) or {}).get("exhausted_reason"))):
            gate = [str(cli_path()), "exec", "resume", "--last",
                    "--json", "-o", str(last_msg), "-m", ac.model,
                    "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check",
                    NO_EVIDENCE_PROMPT]
            rc2, out2, err2, timed_out = run_subprocess(gate, env, workdir, ac.timeout_s)
            out += out2
            err = err2 or err
            traj.tags.append("refused_answer_without_evidence")
        for _ in range(RESUME_MAX):
            if timed_out:
                break
            text = last_msg.read_text().strip() if last_msg.exists() else ""
            if "FINAL ANSWER" in text.upper():
                break
            if (read_ledger(ac.gateway, session) or {}).get("exhausted_reason"):
                break
            # `resume` accepts neither -s nor -C; --last is unambiguous since CODEX_HOME holds one session.
            resume = [str(cli_path()), "exec", "resume", "--last",
                      "--json", "-o", str(last_msg), "-m", ac.model,
                      "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check",
                      RESUME_PROMPT]
            rc2, out2, err2, timed_out = run_subprocess(resume, env, workdir, ac.timeout_s)
            out += out2
            err = err2 or err
            traj.tags.append("resumed_without_final_answer")
            if rc2 not in (0, -1) and not out2:
                break
        text = last_msg.read_text().strip() if last_msg.exists() else ""
        exhausted = bool((read_ledger(ac.gateway, session) or {}).get("exhausted_reason"))
        if needs_forced_final(text, exhausted, timed_out, forced_final_enabled()):
            final = [str(cli_path()), "exec", "resume", "--last",
                     "--json", "-o", str(last_msg), "-m", ac.model,
                     "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check",
                     FORCE_FINAL_PROMPT]
            rc2, out2, err2, timed_out = run_subprocess(final, env, workdir, ac.timeout_s)
            out += out2
            err = err2 or err
            traj.tags.append("forced_final_answer")
    finally:
        if frames_proc is not None and frames_proc.poll() is None:
            frames_proc.terminate()
            try:
                frames_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                frames_proc.kill()
    # Keep the raw stream (resumes concatenated): the Step parser is lossy and the stream holds the images.
    raw_dir = ac.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{HARNESS}__q{item.id}.stream.jsonl"
    raw_path.write_text(out)
    if (err or "").strip():
        (raw_dir / f"{HARNESS}__q{item.id}.stderr.txt").write_text(err)
    traj.raw_transcript = str(raw_path)

    parse_jsonl(out, traj)

    final_text = None
    if last_msg.exists():
        final_text = last_msg.read_text().strip() or None
    if not final_text or "FINAL ANSWER" not in final_text.upper():
        cand = final_message_from_jsonl(out)
        if cand:
            final_text = cand

    ledger = read_ledger(ac.gateway, session)
    # Per-call gateway metadata, including which tools the model was offered.
    traj.gateway_calls = (ledger or {}).pop("call_log", []) or []
    error = None
    if rc not in (0, -1) and not final_text:
        error = f"codex exited {rc}: {(err or out)[-400:]}"
    shutil.rmtree(workdir, ignore_errors=True)
    result = finalise(traj, item, final_text, ledger, timed_out, ac, t0, error)
    if not _branch and os.environ.get("SVH_ROLLBACK_FORK") == "1":
        plan = fork_plan(item, ac, session)
        if plan is not None:
            try:
                run_item(item, plan[0], run_record, _branch=plan[1])
            except Exception as exc:                                    # noqa: BLE001
                # The branch must not cost this episode its record.
                print(f"  q{item.id}: rollback-fork branch failed: {type(exc).__name__}: {exc}", flush=True)
    return result
