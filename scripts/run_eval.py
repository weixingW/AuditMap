#!/usr/bin/env python3
"""Run one evaluation cell: an AuditMap preset on one manifest, against the replicas started by scripts/serve_vllm.sh.

Starts one gateway (127.0.0.1, --gateway-port + i) and one harness process per replica. Questions are claimed one at a
time (SVH_SKIP_DONE=1), so a restarted run skips finished ones. Traces go to OUT/traces, one JSON per question.

  python scripts/run_eval.py --preset configs/presets/auditmap.env --manifest data/vsi/vsi-debiased2362.json \\
      --served qwen3.8-27b --vllm-ports 8000-8007 --workers 6 --out runs/auditmap-qwen38-debiased

For ReVSI or MindCube, pass that benchmark's --videos and --recon-root.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def read_preset(path: str) -> dict[str, str]:
    """KEY=VALUE lines; '#' starts a comment; blank lines are ignored."""
    env = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        key, sep, val = line.partition("=")
        if not sep:
            raise ValueError(f"{path}: not KEY=VALUE: {raw!r}")
        env[key.strip()] = val.strip()
    return env


def parse_ports(spec: str) -> list[int]:
    """'8000-8007' or '8000,8001,8002'."""
    ports: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            ports.extend(range(int(a), int(b) + 1))
        else:
            ports.append(int(part))
    return ports


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def wait_healthy(port: int, seconds: int = 120) -> bool:
    for _ in range(seconds):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5)
            return True
        except Exception:                                                    # noqa: BLE001
            time.sleep(1)
    return False


def done_ids(traces: Path) -> set[str]:
    if not traces.is_dir():
        return set()
    return {f.name.split("__q")[-1].split(".")[0] for f in traces.iterdir() if "__q" in f.name}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", required=True, help="configs/presets/<name>.env")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="run directory; reused to resume")
    ap.add_argument("--served", required=True, help="served model name given to vLLM (--served-model-name)")
    ap.add_argument("--vllm-ports", default="8000-8007", help="ports of the running vLLM replicas, e.g. 8000-8007")
    ap.add_argument("--gateway-port", type=int, default=8787, help="first gateway port (one per replica)")
    ap.add_argument("--workers", type=int, default=6, help="concurrent episodes per replica")
    ap.add_argument("--videos", default=str(ROOT / "data/vsi/videos"))
    ap.add_argument("--recon-root", default="", help="reconstruction cache directory (default: the config's "
                    "geometry.recon_root, data/vsi/recon)")
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--max-tokens", type=int, default=16384, help="per-call output cap applied by the gateway")
    ap.add_argument("--name", default="", help="condition id recorded in every trace (default: the run dir name)")
    args = ap.parse_args()

    preset = read_preset(args.preset)
    mode = preset.pop("MODE", "agent")
    variant = preset.pop("PROMPT_VARIANT", "")
    if mode != "agent":
        sys.exit(f"MODE must be agent, got {mode!r}")
    if preset.get("SVH_SKIP_DONE") != "1":
        sys.exit("agent presets need SVH_SKIP_DONE=1 (question claims); add it to the preset")

    out = Path(args.out).resolve()
    traces, reasoning, logs = out / "traces", out / "reasoning", out / "logs"
    for d in (traces, reasoning, logs):
        d.mkdir(parents=True, exist_ok=True)
    name = args.name or out.name
    vllm_ports = parse_ports(args.vllm_ports)
    if not vllm_ports:
        sys.exit("no vLLM ports given")

    config = args.config
    if args.recon_root:
        cfg = yaml.safe_load(Path(args.config).read_text())
        cfg.setdefault("geometry", {})["recon_root"] = os.path.abspath(args.recon_root)
        config = str(out / "config.yaml")
        Path(config).write_text(yaml.safe_dump(cfg, sort_keys=False))

    env = dict(os.environ)
    env.update(preset)
    env.update({"SVH_CONFIG": config, "SVH_REASONING_DIR": str(reasoning),
                "PYTHONPATH": str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")})
    if variant:
        env["SVH_PROMPT_VARIANT"] = variant
    (out / "run_config.json").write_text(json.dumps(
        {"preset": os.path.abspath(args.preset), "mode": mode, "prompt_variant": variant, "env": preset,
         "manifest": os.path.abspath(args.manifest), "served": args.served, "vllm_ports": vllm_ports,
         "workers": args.workers, "config": config,
         "videos": os.path.abspath(args.videos)}, indent=1))

    gateways: list[subprocess.Popen] = []
    harness: list[subprocess.Popen] = []
    try:
        for i, vp in enumerate(vllm_ports):
            gp = args.gateway_port + i
            if not port_free(gp):
                sys.exit(f"port {gp} is in use; stop the other gateway or pass --gateway-port")
            genv = {**env, "SVH_LOCAL_OPENAI_BASE": f"http://127.0.0.1:{vp}", "SVH_LOCAL_MODELS": args.served,
                    "SVH_LOCAL_MAX_TOKENS": str(args.max_tokens)}
            gateways.append(subprocess.Popen(
                [sys.executable, "-m", "svh.gateway", "--host", "127.0.0.1", "--port", str(gp)],
                cwd=ROOT, env=genv, stdin=subprocess.DEVNULL,
                stdout=open(logs / f"gateway-{gp}.log", "a"), stderr=subprocess.STDOUT))
        for i in range(len(gateways)):
            if not wait_healthy(args.gateway_port + i):
                sys.exit(f"gateway on port {args.gateway_port + i} did not come up; see {logs}")

        items = json.loads(Path(args.manifest).read_text())["items"]
        finished = done_ids(traces)
        n = len(vllm_ports)
        for i in range(n):
            gw = f"http://127.0.0.1:{args.gateway_port + i}"
            cmd = [sys.executable, "-u", "scripts/run_harness.py", "--harness", "codex", "--cogmap",
                   "--config", config, "--manifest", args.manifest, "--videos", args.videos,
                   "--gateway", gw, "--model", args.served, "--condition", name,
                   "--workers", str(args.workers), "--cogmap-root", str(out / f"cogmap_rep{i}"),
                   "--out", str(traces)]
            harness.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                            stdout=open(logs / f"harness_rep{i}.log", "a"),
                                            stderr=subprocess.STDOUT))
        print(f"{len(harness)} replicas x {args.workers} workers on {len(items)} questions "
              f"({len(finished)} already finished); logs in {logs}", flush=True)
        rcs = [p.wait() for p in harness]
        n_done = len(done_ids(traces))
        (out / "RUN_COMPLETE.json").write_text(json.dumps(
            {"questions": len(items), "traces": n_done, "return_codes": rcs, "mode": mode}, indent=1))
        print(f"done: {n_done}/{len(items)} traces, return codes {rcs}", flush=True)
        return 0 if all(rc == 0 for rc in rcs) else 1
    finally:
        for p in harness:
            if p.poll() is None:
                p.terminate()
        for p in gateways:
            p.terminate()


if __name__ == "__main__":
    sys.exit(main())
