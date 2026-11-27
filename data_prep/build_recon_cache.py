#!/usr/bin/env python3
"""Build the Pi3X reconstruction cache used by the geometry tools: one ``<scene_name>.npz`` per video.

Finished videos are skipped, so an interrupted run resumes. After a CUDA OOM the worker restarts and retries the
video at 48 keyframes; a second OOM records it in ``hard.txt``. Keep one ``--out`` per benchmark: files are keyed
by scene name, and VSI-Bench and ReVSI reuse scene names. Pi3X is not bundled: install https://github.com/yyfz/Pi3
(BSD-3-Clause), accept the weights' licence (yyfz233/Pi3X, CC BY-NC 4.0), and pass ``--pi3-src`` if needed.

  python data_prep/build_recon_cache.py --manifest data/vsi/vsi-full5130.json \\
      --videos data/vsi/videos --out data/vsi/recon --gpus 0,1,2,3,4,5,6,7
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                                         # noqa: E402

TARGET_N = 96            # keyframes per video
REDUCED_N = 48           # keyframes after an OOM at TARGET_N
OOM_EXIT = 75            # worker exit code after an out-of-memory error
FATAL_EXIT = 3           # worker exit code for a setup error: no restart
CONF_PROB = 0.5          # confidence threshold for floor / ceiling / footprint statistics
PI3X_REPO = "yyfz233/Pi3X"
PI3X_REVISION = "bb1deea4d7423de5b30691739cb451a3f57dc1d5"


def leaf(key: str) -> str:
    return key.split("/")[-1]


def load_keys(manifests: list[str], list_file: str = "") -> list[str]:
    """Deduplicated video keys ``<dataset>/<scene_name>`` from manifests and/or a list file."""
    keys: list[str] = []
    for m in manifests:
        d = json.loads(Path(m).read_text())
        keys += d.get("videos") or C.sorted_video_keys(d["items"])
    if list_file:
        keys += [x.strip() for x in Path(list_file).read_text().splitlines() if x.strip()]
    out, owner = [], {}
    for k in keys:
        prev = owner.setdefault(leaf(k), k)
        if prev != k:
            raise SystemExit(f"{k} and {prev} share the cache name {leaf(k)}.npz; "
                             "build them into separate --out directories")
        if len(out) < len(owner):
            out.append(k)
    return out


def shard_of(keys: list[str], shard: int, shards: int) -> list[str]:
    return [k for i, k in enumerate(keys) if i % shards == shard]


def read_marks(out: Path, kind: str) -> set[str]:
    p = out / f"{kind}.txt"
    return {x.strip() for x in p.read_text().splitlines() if x.strip()} if p.exists() else set()


def add_mark(out: Path, kind: str, name: str) -> None:
    with open(out / f"{kind}.txt", "a") as fh:
        fh.write(name + "\n")


def pack_cache(pts, conf, pose, metric: float, *, name: str, interval: int, fps: float,
               total: int, target_n: int, forward_s: float) -> tuple[dict, dict]:
    """Cache arrays and meta from Pi3X outputs; up is the negated mean camera y axis, maps are subsampled 2x."""
    N, H, W = conf.shape
    down = pose[:, :3, 1].mean(0)
    down /= np.linalg.norm(down)
    up = -down
    P = pts[conf > CONF_PROB]
    if P.size == 0:
        raise RuntimeError("no confident points")
    h = P @ up
    floor = float(np.percentile(h, 2))
    ceil = float(np.percentile(h, 98))
    cam_h = float(np.median(pose[:, :3, 3] @ up) - floor)

    e1 = np.cross(up, [1.0, 0, 0])
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.cross(up, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    band = P[(h > floor + 0.15) & (h < floor + min(ceil - floor - 0.1, 2.2))]
    if band.size == 0:
        band = P
    uv = np.stack([band @ e1, band @ e2], 1)
    lo, hi = np.percentile(uv, [2, 98], axis=0)

    ph = pts[:, ::2, ::2, :].astype(np.float16)
    ch = (conf[:, ::2, ::2] * 255).astype(np.uint8)
    ts = (np.arange(N) * interval / fps).astype(np.float32)
    arrays = dict(points=ph, conf=ch, poses=pose.astype(np.float32), up=up.astype(np.float32),
                  e1=e1.astype(np.float32), e2=e2.astype(np.float32), timestamps=ts)
    meta = dict(video=name, n_frames=int(N), interval=int(interval), fps=float(fps),
                src_total_frames=int(total), full_hw=[int(H), int(W)],
                store_hw=[int(ph.shape[1]), int(ph.shape[2])], target_n=int(target_n),
                metric=float(metric), floor=floor, ceiling=ceil, cam_height=cam_h,
                footprint_lo=lo.tolist(), footprint_hi=hi.tolist(),
                footprint_wd=(hi - lo).tolist(), area_rect=float(np.prod(hi - lo)),
                forward_s=round(forward_s, 1))
    return arrays, meta


def bake_alignment(arrays: dict, meta: dict, Recon) -> float:
    """Rotate e1/e2 onto the room's walls in place, as ``Recon.load`` would, and record ``align_deg``."""
    r = Recon(points=arrays["points"], conf=arrays["conf"], poses=arrays["poses"],
              up=arrays["up"], e1=arrays["e1"], e2=arrays["e2"],
              timestamps=arrays["timestamps"], meta=dict(meta))
    deg = r.align_to_room()
    arrays["e1"], arrays["e2"] = r.e1.astype(np.float32), r.e2.astype(np.float32)
    if "align_deg" in r.meta:
        meta.update(align_deg=r.meta["align_deg"], footprint_wd=r.meta["footprint_wd"],
                    area_rect=r.meta["area_rect"])
    else:
        meta.update(align_deg=0.0)
    return float(deg)


def save_cache(path: Path, arrays: dict, meta: dict) -> None:
    # The temporary name must end in .npz: savez_compressed appends the extension otherwise.
    tmp = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(tmp, **arrays, meta=np.array(json.dumps(meta), dtype=object))
    os.replace(tmp, path)


def read_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return json.loads(str(z["meta"]))


def load_pi3(pi3_src: str = ""):
    if pi3_src:
        sys.path.insert(0, str(Path(pi3_src).resolve()))
    try:
        from pi3.models.pi3x import Pi3X
        from pi3.utils.basic import load_images_as_tensor
    except ImportError as exc:
        raise SystemExit("cannot import the official Pi3 code (pi3.models.pi3x): clone "
                         "https://github.com/yyfz/Pi3, install its requirements, and pass --pi3-src "
                         "<clone> or put the clone on PYTHONPATH") from exc
    return Pi3X, load_images_as_tensor


def code_revision(module) -> str | None:
    try:
        d = Path(module.__file__).resolve().parent
        return subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip() or None
    except Exception:                                                       # noqa: BLE001
        return None


def make_reconstructor(model, load_images, torch, device: str = "cuda"):
    import cv2

    def reconstruct(video: Path, name: str, target_n: int) -> tuple[dict, dict]:
        if not video.is_file():
            raise FileNotFoundError(f"no video at {video}")
        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not total or not fps:
            raise RuntimeError(f"undecodable: total={total} fps={fps}")
        interval = max(1, round(total / target_n))
        t0 = time.time()
        imgs = load_images(str(video), interval=interval).to(device)
        try:
            with torch.no_grad(), torch.amp.autocast(device, dtype=torch.bfloat16):
                r = model(imgs[None])
            fwd = time.time() - t0
            pts = r["points"][0].float().cpu().numpy()
            conf = torch.sigmoid(r["conf"][0]).float().cpu().numpy()[..., 0]
            pose = r["camera_poses"][0].float().cpu().numpy()
            metric = float(r["metric"][0])
            del r
        finally:
            del imgs
            torch.cuda.empty_cache()
        return pack_cache(pts, conf, pose, metric, name=name, interval=interval, fps=fps,
                          total=total, target_n=target_n, forward_s=fwd)

    return reconstruct


def oom_types(torch) -> tuple:
    return (torch.cuda.OutOfMemoryError,)


def run_worker(keys: list[str], out: Path, video_root: Path, shard: int, shards: int,
               target_n: int, make_recon, oom_errors: tuple, bake_fn=None) -> int:
    """Reconstruct this shard's unfinished videos; returns 0, or OOM_EXIT after an OOM.

    ``make_recon()`` is called only when there is work and returns ``(reconstruct, extra_meta)``.
    """
    out.mkdir(parents=True, exist_ok=True)
    mine = shard_of(keys, shard, shards)
    reduced, hard = read_marks(out, "reduced"), read_marks(out, "hard")
    todo = [k for k in mine if not (out / f"{leaf(k)}.npz").exists() and leaf(k) not in hard]
    print(f"shard {shard}/{shards}: {len(mine)} assigned, {len(todo)} to do", flush=True)
    if not todo:
        return 0
    reconstruct, extra_meta = make_recon()
    reduced_n = min(REDUCED_N, max(1, target_n // 2))
    ok = 0
    with open(out / f"failures_shard{shard}.log", "a") as fails:
        for i, key in enumerate(todo, 1):
            name = leaf(key)
            retry = name in reduced
            tn = reduced_n if retry else target_n
            try:
                arrays, meta = reconstruct(video_root / f"{key}.mp4", name, tn)
                meta.update(extra_meta, video_key=key, oom_retry=retry)
                deg = bake_fn(arrays, meta) if bake_fn else None
                save_cache(out / f"{name}.npz", arrays, meta)
                ok += 1
                print(f"[{i}/{len(todo)}] {name:16s} N={meta['n_frames']:3d} int={meta['interval']:3d} "
                      f"{meta['forward_s']:5.1f}s cam_h={meta['cam_height']:.2f}m "
                      f"ceil={meta['ceiling'] - meta['floor']:.2f}m tn={tn}"
                      + (f" align={deg:.1f}deg" if deg is not None else ""), flush=True)
            except Exception as exc:                                        # noqa: BLE001
                if isinstance(exc, oom_errors) or "out of memory" in str(exc).lower():
                    # No in-process retry: the allocator stays fragmented after an OOM.
                    mark = "hard" if retry else "reduced"
                    add_mark(out, mark, name)
                    fails.write(f"{key}\tOOM at {tn} keyframes; marked {mark}\n")
                    fails.flush()
                    print(f"[{i}/{len(todo)}] {name}: OOM at {tn} -> {mark}; exiting for a clean "
                          "restart", flush=True)
                    return OOM_EXIT
                fails.write(f"{key}\t{type(exc).__name__}: {exc}\n{traceback.format_exc()}\n")
                fails.flush()
                print(f"[{i}/{len(todo)}] {name}: FAILED {type(exc).__name__}: {exc}", flush=True)
    print(f"shard {shard} done: {ok}/{len(todo)} succeeded", flush=True)
    return 0


def supervise(cmd: list[str], env: dict | None = None, log=None, max_restarts: int = 25,
              max_crashes: int = 3, pause_s: float = 3.0) -> int:
    """Run ``cmd`` until it exits 0, restarting after OOMs and a few crashes; setup errors are not retried."""
    crashes, rc = 0, 1
    for attempt in range(1, max_restarts + 1):
        rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT if log else None)
        print(f"[supervisor] attempt {attempt} exited {rc}", file=log or sys.stdout, flush=True)
        if rc in (0, 2, FATAL_EXIT):
            return rc
        if rc != OOM_EXIT:
            crashes += 1
            if crashes >= max_crashes:
                return rc
        time.sleep(pause_s)
    return rc


def bake_existing(out: Path, shard: int, shards: int, Recon) -> int:
    """Bake the alignment into this shard's caches in ``out`` that lack it."""
    files = sorted(p for p in out.glob("*.npz") if not p.name.startswith("."))
    n = 0
    for i, p in enumerate(files):
        if i % shards != shard:
            continue
        with np.load(p, allow_pickle=True) as z:
            arrays = {k: z[k] for k in z.files if k != "meta"}
            meta = json.loads(str(z["meta"]))
        if meta.get("align_deg") is not None:
            continue
        deg = bake_alignment(arrays, meta, Recon)
        save_cache(p, arrays, meta)
        n += 1
        print(f"  {p.name}: baked {deg:.1f} deg", flush=True)
    print(f"baked {n} of {len(files)} caches in shard {shard}/{shards}")
    return 0


def status(keys: list[str], out: Path) -> int:
    done, unbaked, retried = [], [], []
    for k in keys:
        p = out / f"{leaf(k)}.npz"
        if p.exists():
            done.append(k)
            meta = read_meta(p)
            if meta.get("align_deg") is None:
                unbaked.append(k)
            if meta.get("oom_retry") or meta.get("target_n", TARGET_N) != TARGET_N:
                retried.append(k)
    hard, have = read_marks(out, "hard"), set(done)
    missing = [k for k in keys if k not in have]
    failed = set()
    for log in out.glob("failures_shard*.log"):
        failed |= {line.split("\t")[0] for line in log.read_text().splitlines() if "\t" in line}
    print(f"{len(keys)} videos: {len(done)} cached ({len(unbaked)} without baked alignment, "
          f"{len(retried)} at reduced keyframes), {len(missing)} missing "
          f"({len([k for k in missing if leaf(k) in hard])} marked hard)")
    still = sorted(k for k in missing if k in failed)
    if still:
        print(f"missing and logged as failed ({len(still)}): {', '.join(still[:20])}")
    return 0 if not missing else 1


def worker_cmd(a, shard: int, shards: int) -> list[str]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
           "--videos", str(Path(a.videos).resolve()), "--out", str(Path(a.out).resolve()),
           "--shard", str(shard), "--shards", str(shards), "--target-n", str(a.target_n),
           "--model", a.model, "--revision", a.revision]
    for m in a.manifest:
        cmd += ["--manifest", str(Path(m).resolve())]
    if a.list:
        cmd += ["--list", str(Path(a.list).resolve())]
    if a.pi3_src:
        cmd += ["--pi3-src", str(Path(a.pi3_src).resolve())]
    if a.repo_root:
        cmd += ["--repo-root", str(Path(a.repo_root).resolve())]
    if a.no_bake:
        cmd += ["--no-bake"]
    return cmd


def child_env(gpu: str | None = None) -> dict:
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    if "PYTORCH_CUDA_ALLOC_CONF" not in env and "PYTORCH_ALLOC_CONF" not in env:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"     # limits fragmentation
    return env


def worker_main(a, keys: list[str], out: Path) -> int:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("the reconstruction worker needs PyTorch with CUDA") from exc
    Recon = None if a.no_bake else C.import_recon(a.repo_root or None)

    def make_recon():
        Pi3X, load_images = load_pi3(a.pi3_src)
        model = Pi3X.from_pretrained(a.model, revision=a.revision, strict=True).to("cuda").eval()
        extra = {"model_repository": a.model,
                 "model_revision": None if Path(a.model).is_dir() else a.revision,
                 "pi3_code_revision": code_revision(sys.modules[Pi3X.__module__])}
        return make_reconstructor(model, load_images, torch), extra

    bake = (lambda arrays, meta: bake_alignment(arrays, meta, Recon)) if Recon else None
    return run_worker(keys, out, Path(a.videos), a.shard, a.shards, a.target_n, make_recon,
                      oom_types(torch), bake)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", action="append", default=[],
                    help="manifest whose videos to reconstruct (repeatable)")
    ap.add_argument("--list", default="", help="file with one <dataset>/<scene_name> per line")
    ap.add_argument("--videos", default="data/vsi/videos", help="video root: <videos>/<dataset>/<scene>.mp4")
    ap.add_argument("--out", default="data/vsi/recon", help="cache directory: <out>/<scene>.npz")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--gpus", default="", help="comma-separated GPU ids; one worker per GPU")
    ap.add_argument("--target-n", type=int, default=TARGET_N, help="keyframes per video")
    ap.add_argument("--model", default=PI3X_REPO, help="Hub id or local directory of the Pi3X weights")
    ap.add_argument("--revision", default=PI3X_REVISION, help="Hub revision of the weights")
    ap.add_argument("--pi3-src", default="", help="directory that contains the official `pi3` package")
    ap.add_argument("--repo-root", default="", help="repository root holding the `svh` package")
    ap.add_argument("--no-bake", action="store_true", help="do not bake the room alignment")
    ap.add_argument("--bake-only", action="store_true",
                    help="only bake the alignment into existing caches in --out")
    ap.add_argument("--status", action="store_true", help="report progress and exit")
    ap.add_argument("--max-restarts", type=int, default=25)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    out = Path(a.out)

    if a.bake_only:
        return bake_existing(out, a.shard, a.shards, C.import_recon(a.repo_root or None))
    if not a.manifest and not a.list:
        ap.error("give --manifest and/or --list")
    keys = load_keys(a.manifest, a.list)
    if a.status:
        return status(keys, out)
    if not 0 <= a.shard < a.shards:
        ap.error("need 0 <= --shard < --shards")

    if a.worker:
        try:
            return worker_main(a, keys, out)
        except SystemExit as exc:
            if isinstance(exc.code, str):                # a setup error
                print(exc.code, file=sys.stderr, flush=True)
                return FATAL_EXIT
            raise

    if not a.no_bake:
        C.import_recon(a.repo_root or None)          # fail here rather than in every worker
    out.mkdir(parents=True, exist_ok=True)
    if not a.gpus:
        return supervise(worker_cmd(a, a.shard, a.shards), child_env(), max_restarts=a.max_restarts)
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    (out / "logs").mkdir(exist_ok=True)
    rcs = [1] * len(gpus)

    def one(i: int, gpu: str) -> None:
        with open(out / "logs" / f"shard{i}.log", "a") as log:
            rcs[i] = supervise(worker_cmd(a, i, len(gpus)), child_env(gpu), log, a.max_restarts)

    threads = [threading.Thread(target=one, args=(i, g)) for i, g in enumerate(gpus)]
    for t in threads:
        t.start()
    print(f"started {len(gpus)} workers; logs in {out / 'logs'}", flush=True)
    for t in threads:
        t.join()
    print(f"worker exit codes: {rcs}")
    status(keys, out)
    return 0 if not any(rcs) else 1


if __name__ == "__main__":
    sys.exit(main())
