#!/usr/bin/env python3
"""Build the MindCube-Tiny manifest (1,050 questions), its id map and lossless 1 fps videos.

Source: Hugging Face ``MLL-Lab/MindCube`` (MIT) at ``HF_REVISION``. The views of each question become a video with
view k at k-1 seconds, encoded losslessly and verified pixel-exact; questions with the same views share a video.
``mc_idmap.json`` maps item ids to MindCube ids and settings, for the per-setting scores.

  python data_prep/prepare_mindcube.py --src data/mindcube/hf --out data/mindcube --download
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                                         # noqa: E402

HF_REPO = "MLL-Lab/MindCube"
HF_REVISION = "9c941b46a6bd65b6914669ef7a579948fc9c8467"
ZIP_NAME = "data.zip"
ZIP_SHA256 = "714c8961d66e9662c826d2202493a7d86cbe31797cf41e3a0567cb4d72b0aaa8"
TINY_JSONL = "raw/MindCube_tinybench.jsonl"       # relative to the archive's top-level data folder
TINY_JSONL_SHA256 = "0289eb82d81ff9aa0201ae75f86da7fd1924cf23dc202856d0579a0effd22ac8"

NAME = "mc_tiny1050"
IDMAP_NAME = "mc_idmap.json"
ID_BASE = 31_000_000
DATASET = "mindcube"
EXPECTED_ITEMS_SHA256 = "b3b359e0dcba40badec635733b3a716b670afa2e8c81bb61a6df1eb990fe5d6e"

_OPTION = re.compile(r"(?:(?<=\s)|^)([A-E])\.\s")


def setting(mindcube_id: str) -> str:
    """rotation / among / around, from the official id (e.g. ``among_group693_q1_5_2``)."""
    s = mindcube_id.split("_")[0]
    return "around" if s.startswith("around") else s


def video_name(images) -> str:
    return "mc_" + hashlib.sha1("|".join(images).encode()).hexdigest()[:12]


def split_options(question: str):
    """``(stem, ["A. ...", "B. ..."])`` from the question's last run of inline options, or None."""
    ms = list(_OPTION.finditer(question))
    starts = [i for i, m in enumerate(ms) if m.group(1) == "A"]
    if not starts:
        return None
    run = ms[starts[-1]:]
    letters = [m.group(1) for m in run]
    if letters != list("ABCDE"[:len(letters)]) or len(letters) < 2:
        return None
    stem = question[:run[0].start()].strip()
    opts = []
    for i, m in enumerate(run):
        end = run[i + 1].start() if i + 1 < len(run) else len(question)
        opts.append(f"{m.group(1)}. {question[m.end():end].strip()}")
    return stem, opts


def build(rows: list[dict]) -> tuple[dict, dict]:
    """(manifest, idmap) from the rows of MindCube_tinybench.jsonl, in file order."""
    items, idmap = [], {}
    for i, r in enumerate(rows):
        qid, vid = ID_BASE + i, video_name(r["images"])
        it = {"id": qid, "dataset": DATASET, "scene_name": vid, "question_type": "mindcube",
              "question": r["question"], "ground_truth": r["gt_answer"], "options": None}
        parsed = split_options(r["question"])
        if (parsed is None or it["ground_truth"] not in [o[0] for o in parsed[1]]
                or _OPTION.search(parsed[0])):
            raise SystemExit(f"{r['id']}: cannot split the options off the question")
        it["question"], it["options"] = parsed
        items.append(it)
        idmap[str(qid)] = {"mindcube_id": r["id"], "setting": setting(r["id"]), "video": vid,
                           "n_views": len(r["images"])}
    C.validate_items(items)
    return {"name": NAME, "items": items}, idmap


def open_source(path: Path) -> C.Source:
    """data.zip, a directory holding it, or an extracted tree (with or without the data folder)."""
    if path.is_dir() and (path / ZIP_NAME).is_file():
        path = path / ZIP_NAME
    if path.is_file():
        src = C.Source(path, prefix="data")
        return src if src.exists(TINY_JSONL) else C.Source(path)
    for prefix in ("data", ""):
        src = C.Source(path, prefix=prefix)
        if src.exists(TINY_JSONL):
            return src
    raise SystemExit(f"no {ZIP_NAME} or extracted {TINY_JSONL} under {path}")


def find_ffmpeg(explicit: str = "") -> str:
    exe = explicit or shutil.which("ffmpeg") or ""
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    if not exe:
        raise SystemExit("ffmpeg not found: install it, `pip install imageio-ffmpeg`, or pass --ffmpeg")
    enc = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if "libx264rgb" not in enc:
        raise SystemExit(f"{exe} has no libx264rgb encoder (needed for lossless RGB video)")
    return exe


def encode_views(images, out: Path, ffmpeg: str) -> None:
    """Write ``images`` (PIL RGB, one size) as a lossless 1 fps mp4 and verify it decodes exactly."""
    import cv2
    import numpy as np
    if len({im.size for im in images}) != 1:
        raise ValueError(f"{out.name}: views differ in size {sorted({im.size for im in images})}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp.mp4")
    try:
        with tempfile.TemporaryDirectory() as d:
            for i, im in enumerate(images):
                im.save(os.path.join(d, f"{i:03d}.png"))
            subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-framerate", "1",
                            "-i", os.path.join(d, "%03d.png"), "-c:v", "libx264rgb", "-qp", "0",
                            "-pix_fmt", "bgr24", str(tmp)], check=True)
        cap = cv2.VideoCapture(str(tmp))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        if len(frames) != len(images):
            raise ValueError(f"{out.name}: decoded {len(frames)} frames, expected {len(images)}")
        for k, (fr, im) in enumerate(zip(frames, images), 1):
            ref = np.asarray(im)
            if fr.shape != ref.shape or not np.array_equal(fr[:, :, ::-1], ref):
                raise ValueError(f"{out.name}: frame {k} does not decode to its source image")
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


def make_video(src: C.Source, images, out: Path, ffmpeg: str) -> str:
    if out.exists():
        return "present"
    from PIL import Image
    views = [Image.open(io.BytesIO(src.read_bytes(p))).convert("RGB") for p in images]
    encode_views(views, out, ffmpeg)
    return "written"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/mindcube/hf",
                    help="data.zip, a directory holding it, or the extracted archive")
    ap.add_argument("--out", default="data/mindcube", help="where the manifest, idmap and videos/ go")
    ap.add_argument("--download", action="store_true",
                    help="fetch data.zip (644 MB) from the Hugging Face Hub at the pinned revision")
    ap.add_argument("--revision", default=HF_REVISION)
    ap.add_argument("--no-videos", action="store_true", help="write the manifest and idmap only")
    ap.add_argument("--ffmpeg", default="", help="ffmpeg executable with libx264rgb (default: PATH)")
    ap.add_argument("--workers", type=int, default=4, help="videos encoded in parallel")
    ap.add_argument("--verify-zip", action="store_true", help="check data.zip's sha256")
    ap.add_argument("--allow-source-mismatch", action="store_true",
                    help="continue when the question file is not the pinned one")
    a = ap.parse_args(argv)

    src_path, out = Path(a.src), Path(a.out)
    if a.download and not src_path.is_file() and not (src_path / ZIP_NAME).is_file():
        dest = src_path.parent if src_path.suffix == ".zip" else src_path
        C.hf_fetch(HF_REPO, ZIP_NAME, a.revision, dest)
        src_path = dest / ZIP_NAME
    src = open_source(src_path)
    if a.verify_zip and src.path.is_file():
        C.check_sha256(src.path, ZIP_SHA256, ZIP_NAME)
    raw = src.read_bytes(TINY_JSONL)
    if C.sha256_bytes(raw) != TINY_JSONL_SHA256:
        msg = f"{TINY_JSONL}: not the pinned file (sha256 {C.sha256_bytes(raw)})"
        if not a.allow_source_mismatch:
            raise SystemExit(msg + "; pass --allow-source-mismatch to continue anyway")
        print("  WARNING: " + msg, file=sys.stderr)
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]

    manifest, idmap = build(rows)
    C.write_json(out / f"{NAME}.json", manifest)
    C.write_json(out / IDMAP_NAME, idmap)
    print("manifest:")
    C.report_digest(NAME, manifest["items"], EXPECTED_ITEMS_SHA256)
    n_videos = len({it["scene_name"] for it in manifest["items"]})
    print(f"  wrote {out / (NAME + '.json')} ({len(manifest['items'])} items, {n_videos} videos) "
          f"and {out / IDMAP_NAME}")
    if a.no_videos:
        return 0

    ffmpeg = find_ffmpeg(a.ffmpeg)
    tuples = {}
    for r in rows:
        tuples.setdefault(video_name(r["images"]), r["images"])
    vdir = out / "videos" / DATASET
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futs = {k: pool.submit(make_video, src, imgs, vdir / f"{k}.mp4", ffmpeg)
                for k, imgs in sorted(tuples.items())}
        status, failed = {"present": 0, "written": 0}, []
        for k, f in futs.items():
            try:
                status[f.result()] += 1
            except Exception as exc:                                        # noqa: BLE001
                failed.append(k)
                print(f"  {k}: FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"  videos: {status['present']} already present, {status['written']} written "
          f"(decoded pixel-identical to the source views), {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
