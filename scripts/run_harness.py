#!/usr/bin/env python3
"""Run the Codex agent over a benchmark manifest: one episode per question, each with its own MCP server (pinned to
one video) and gateway session (per-question budgets). Usually launched by scripts/run_eval.py with a preset.

  python -m svh.gateway --port 8787 &            # with SVH_LOCAL_OPENAI_BASE / SVH_LOCAL_MODELS set
  python scripts/run_harness.py --harness codex --cogmap --model <served-model> --manifest <m.json>
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from svh.bench.vsi import load_manifest                                # noqa: E402
from svh.harnesses.base import AdapterConfig, harness_timeout_s        # noqa: E402
from svh.pinning import (HarnessRecord, ModelRecord, RunRecord, STANDING_DEVIATIONS,
                         config_hash, environment_snapshot, git_commit,
                         git_dirty)                                    # noqa: E402
from svh.prompt import PROMPT_VERSION                                  # noqa: E402
from svh.tools.mcp_server import TOOL_NAMES, TOOLS_VERSION             # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Modules under svh/harnesses.
HARNESSES = ("codex",)


def _gateway_config(gateway: str) -> dict:
    """The settings the gateway is actually serving; fails rather than falling back to defaults."""
    import httpx
    try:
        r = httpx.get(f"{gateway}/healthz", timeout=15)
        r.raise_for_status()
        return r.json() or {}
    except Exception as exc:                                           # noqa: BLE001
        raise SystemExit(
            f"could not read {gateway}/healthz ({exc}). Start the gateway first: "
            f"python3 -m svh.gateway --port {gateway.rsplit(':', 1)[-1]}") from exc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", default="codex", choices=HARNESSES)
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--manifest", default="")
    ap.add_argument("--no-geometry", action="store_true",
                    help="blank geometry.recon_root so the MCP server exposes only the four "
                         "frame tools and the frame-tool prompt (prompt_v1) is used")
    ap.add_argument("--cogmap", action="store_true",
                    help="run with the cognitive map: seed a chronological map per question and "
                         "advertise the map tools (SVH_PROMPT_VARIANT=D or E3). Requires the "
                         "reconstruction, so do NOT combine with --no-geometry. Ignored under "
                         "SVH_NO_MAP=1")
    ap.add_argument("--cogmap-inject", action="store_true",
                    help="attach the current cognitive map IMAGE to every model request. Off by "
                         "default (the released runs inject the map as text instead, "
                         "SVH_MAP_INJECT_TEXT=1 on the gateway)")
    ap.add_argument("--cogmap-root", default="",
                    help="override cogmap.root. Maps are keyed by video and question only, so "
                         "two harnesses run in parallel on the same question would otherwise "
                         "write the same directory and corrupt each other's map")
    ap.add_argument("--cogmap-warm-from", default="",
                    help="EXPERIMENT ONLY: start each map from the finished map of this "
                         "question id on the same video, instead of a fresh even-sample "
                         "draft. Breaks per-question independence, so never use it for a "
                         "scored condition")
    ap.add_argument("--condition", default="",
                    help="condition_id prefix recorded in every trajectory (default phase0a)")
    ap.add_argument("--videos", default=str(ROOT / "data/vsi/videos"))
    ap.add_argument("--gateway", default="http://127.0.0.1:8787")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--skip-ids", default="",
                    help="comma-separated question ids to EXCLUDE. Needed because a video "
                         "whose reconstruction cannot be built has to be dropped from a "
                         "geometry condition explicitly, rather than failing every item on it")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", required=True,
                    help="model id as served by the upstream; it must be listed in the gateway's "
                         "SVH_LOCAL_MODELS")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.no_geometry:
        cfg.setdefault("geometry", {})["recon_root"] = ""
    args.cogmap = wants_cogmap(args.cogmap)
    if args.cogmap:
        cfg.setdefault("cogmap", {})["enabled"] = True
        if args.cogmap_root:
            cfg["cogmap"]["root"] = args.cogmap_root
        if args.cogmap_inject:
            cfg["cogmap"]["inject"] = True
        if not (cfg.get("geometry") or {}).get("recon_root"):
            raise SystemExit("--cogmap needs the reconstruction; drop --no-geometry")
    # The gateway (a separate process) decides image eviction: record its live values, and refuse to run if they
    # differ from the config loaded here.
    live = _gateway_config(args.gateway)
    for key in ("image_eviction_turns", "image_eviction_chunk"):
        mine = cfg.get("budgets", {}).get(key)
        theirs = live.get(key)
        if mine is not None and theirs is not None and int(mine) != int(theirs):
            raise SystemExit(
                f"gateway/config mismatch on {key}: this process loaded {mine} from "
                f"{args.config}, the gateway at {args.gateway} is serving {theirs}. The gateway "
                f"decides, so the run would be mislabelled. Restart it with "
                f"`python3 -m svh.gateway --port "
                f"{args.gateway.rsplit(':', 1)[-1]}` after editing the config.")
        if theirs is not None:
            cfg.setdefault("budgets", {})[key] = int(theirs)

    manifest = args.manifest or str(ROOT / cfg["benchmark"]["harness_manifest"])
    items = load_manifest(manifest)
    if args.ids:
        want = {int(x) for x in args.ids.split(",") if x.strip()}
        items = [i for i in items if i.id in want]
    if args.skip_ids:
        drop = {int(x) for x in args.skip_ids.split(",") if x.strip()}
        before = len(items)
        items = [i for i in items if i.id not in drop]
        print(f"skipping {before - len(items)} of {before} items: {sorted(drop)}")
    if args.limit:
        items = items[:args.limit]

    model = args.model
    out_dir = Path(args.out or (ROOT / f"trajectories/phase0a-{args.harness}"))
    mod = importlib.import_module(f"svh.harnesses.{args.harness}")

    ac = AdapterConfig(
        gateway=args.gateway, video_root=args.videos, model=model,
        condition_id=(f"{args.condition}-{args.harness}" if args.condition
                      else f"phase0a-{args.harness}"), out_dir=out_dir, cfg=cfg,
        max_long_edge=cfg["frames"]["max_long_edge"],
        image_format=cfg["frames"]["format"],
        replay_max=32,
        timeout_s=harness_timeout_s(cfg),
    )

    rec = RunRecord(
        condition_id=ac.condition_id,
        git_commit=git_commit(), git_dirty=git_dirty(), config_hash=config_hash(cfg),
        model=ModelRecord(id=model, access_path="gateway->openai-compatible",
                          upstream=live.get("endpoint"),
                          max_tokens=cfg["model"]["max_tokens"],
                          thinking=cfg["model"].get("thinking")),
        harness=HarnessRecord(
            name=args.harness,
            version=getattr(mod, "harness_version", lambda: "unknown")(),
            protocol=getattr(mod, "PROTOCOL", "anthropic-messages"),
            non_default_config={"denied_tools": getattr(mod, "DENIED_TOOLS", []),
                                "max_turns": cfg["budgets"]["max_tool_calls"]}),
        tool_version=TOOLS_VERSION, tools_available=TOOL_NAMES,
        prompt_version=PROMPT_VERSION,
        frames_max_long_edge=cfg["frames"]["max_long_edge"],
        budgets=cfg["budgets"], benchmark="VSI-Bench",
        subset=Path(manifest).stem,
        subset_seed=cfg["benchmark"]["dev_subset_seed"],
        timestamp=datetime.now(timezone.utc).isoformat(),
        environment=environment_snapshot(), deviations=STANDING_DEVIATIONS)
    run_record = rec.to_dict()

    print(f"{args.harness}: {len(items)} items | model={model} | "
          f"harness_version={run_record['harness']['version']} | workers={args.workers}")
    print(f"  budgets: {cfg['budgets']}")
    seed = None
    if args.cogmap and lazy_seeding():
        # Seed each map right after its question is claimed (run_or_skip), so another job sharing the output
        # directory cannot re-seed a map mid-episode.
        from svh.harnesses.base import bootstrap_cogmap
        seed = lambda it: bootstrap_cogmap(it, ac, args.cogmap_warm_from)  # noqa: E731
        print("  cogmap: seeded per question when it is claimed (SVH_SKIP_DONE=1)")
    elif args.cogmap:
        # Seed every draft map before any agent starts, so a seeding failure is not attributed to the agent.
        # Threads suffice: the work is numpy, PIL and ffmpeg, which release the GIL.
        from concurrent.futures import ThreadPoolExecutor as _Pool
        from svh.harnesses.base import bootstrap_cogmap
        seeded = 0
        unseedable: list[str] = []
        t_seed = time.time()
        # A question that cannot be seeded is dropped and reported instead of aborting the run.
        with _Pool(max_workers=max(1, args.workers)) as sx:
            sfuts = {sx.submit(bootstrap_cogmap, it, ac, args.cogmap_warm_from): it
                     for it in items}
            for n, f in enumerate(as_completed(sfuts), 1):
                it = sfuts[f]
                try:
                    info = f.result()
                except Exception as e:                                 # noqa: BLE001
                    unseedable.append(f"q{it.id} ({it.video_key}): {type(e).__name__}")
                    continue
                if info:
                    seeded += 1
                if n % 250 == 0 or n == len(items):
                    print(f"  cogmap: seeded {n}/{len(items)} in "
                          f"{time.time() - t_seed:.0f}s", flush=True)
        how = (f"warm from q{args.cogmap_warm_from}" if args.cogmap_warm_from
               else f"{cfg['cogmap'].get('bootstrap_anchors')} even anchors")
        print(f"  cogmap: seeded {seeded}/{len(items)} maps ({how}), "
              f"image_eviction_turns={cfg['budgets']['image_eviction_turns']}")
        if unseedable:
            print(f"  cogmap: DROPPED {len(unseedable)} question(s) that could not be seeded:")
            for line in unseedable[:10]:
                print(f"    {line}")
            drop = {q.split()[0][1:] for q in unseedable}
            items = [it for it in items if str(it.id) not in drop]

    results, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_or_skip, mod, it, ac, run_record, seed): it for it in items}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:                                     # noqa: BLE001
                it = futs[f]
                r = {"id": it.id, "type": it.question_type, "score": None,
                     "tags": [], "error": f"{type(e).__name__}: {e}",
                     "answer": None, "gt": it.ground_truth, "usage": {},
                     "runtime": None, "n_tool_calls": 0,
                     "n_visual_observations": 0}
            results.append(r)
            mark = "ERR" if r["error"] else (f"{r['score']:.2f}" if r["score"] is not None else "-")
            print(f"  [{n}/{len(items)}] q{r['id']:<6} {r['type']:<26} {mark:<5} "
                  f"pred={str(r['answer'])[:12]:<12} gt={str(r['gt'])[:8]:<8} "
                  f"tools={r['n_tool_calls']:<3} imgs={r['n_visual_observations']:<4} "
                  f"{(r['runtime'] or 0):.0f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw_results.json").write_text(
        json.dumps({"run_record": run_record, "results": results}, indent=1,
                   default=str))
    print(f"\nwall clock {time.time() - t0:.0f}s | wrote {out_dir}/raw_results.json")
    return 0


def wants_cogmap(flag: bool) -> bool:
    """--cogmap, unless SVH_NO_MAP=1 (the map-off arm), so a launcher can always pass --cogmap."""
    return bool(flag) and os.environ.get("SVH_NO_MAP") != "1"


def lazy_seeding() -> bool:
    """Seed each map when its question is claimed (SVH_SKIP_DONE=1) rather than upfront."""
    return os.environ.get("SVH_SKIP_DONE") == "1"


def run_or_skip(mod, it, ac, run_record, seed=None):
    """Run one item; with SVH_SKIP_DONE=1, skip it if its trace exists or another job holds its claim."""
    skip = lambda tag: {"id": it.id, "type": it.question_type, "score": None, "tags": [tag], "error": None,
                        "answer": None, "gt": it.ground_truth, "usage": {}, "runtime": 0, "n_tool_calls": 0,
                        "n_visual_observations": 0}
    if os.environ.get("SVH_SKIP_DONE") != "1":
        return mod.run_item(it, ac, run_record)
    if any(Path(ac.out_dir).glob(f"*__q{it.id}.json")):
        return skip("skipped_done")
    # Claims are created atomically; one untouched for CLAIM_STALE_S belongs to a dead job and is taken over.
    claims = Path(ac.out_dir) / ".claims"
    claims.mkdir(parents=True, exist_ok=True)
    claim = claims / f"q{it.id}"
    try:
        if claim.exists() and time.time() - claim.stat().st_mtime > CLAIM_STALE_S:
            claim.unlink()
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return skip("skipped_running")
    with os.fdopen(fd, "w") as fh:
        fh.write(f"{socket.gethostname()} {os.getpid()} {time.time():.0f}\n")
    # Heartbeat: the claim is touched while its item runs.
    import threading
    done = threading.Event()

    def beat():
        while not done.wait(CLAIM_BEAT_S):
            try:
                os.utime(claim)
            except OSError:
                pass
    threading.Thread(target=beat, daemon=True).start()
    try:
        if seed is not None:
            try:
                seed(it)
            except Exception as e:                                         # noqa: BLE001
                # As with upfront seeding, an unseedable map skips the item rather than ending the run.
                claim.unlink(missing_ok=True)
                return {**skip("unseedable"), "error": f"{type(e).__name__}: {e}"[:300]}
        return mod.run_item(it, ac, run_record)
    finally:
        done.set()


CLAIM_BEAT_S = 60
CLAIM_STALE_S = 10 * 60


if __name__ == "__main__":
    raise SystemExit(main())
