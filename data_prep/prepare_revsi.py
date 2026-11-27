#!/usr/bin/env python3
"""Build the ReVSI-Tiny manifest (1,093 all-frame questions) and lay out its videos.

Source: Hugging Face ``3dlg-hcvc/ReVSI`` (annotations Apache-2.0) at ``HF_REVISION``. Question types are mapped onto
VSI-Bench's (``TYPE_MAP``; originals in ``revsi_types.json``). ``revsi-tiny1092.json`` keeps its legacy name but
holds all 1,093 ids. ReVSI re-processed its videos: keep its videos and reconstructions apart from VSI-Bench's.

  python data_prep/prepare_revsi.py --src data/revsi/hf --out data/revsi --download
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                                         # noqa: E402

HF_REPO = "3dlg-hcvc/ReVSI"
HF_REVISION = "345a811321e2c9ec2b91a2e8df13e3a124584fa8"
PARQUET = "all_frame/test-00000-of-00001.parquet"
TINY_IDS = "metadata/tiny_set_question_ids.txt"
VIDEO_ZIP = "video.zip"
SHA256 = {
    PARQUET: "d7b1daf6b4ab3cbb6191b775ee0d300745fa270439417c21dec034e27658b9e4",
    TINY_IDS: "f45463c08f122daf001f68317ced7e01084c56be7a43d6f0b6ad40d65ddfd205",
    VIDEO_ZIP: "7d10f8a538b1a03e83c8c01b9c11a595db6b49d661e22f2dc513358f8eabb9fe",
}
VIDEO_ZIP_SIZE = 4866738106
SOURCE_LABEL = "3dlg-hcvc/ReVSI all_frame"
TINY_NAME = "revsi-tiny1092"
FULL_NAME = "revsi-full6808"
EXPECTED_ITEMS_SHA256 = {TINY_NAME: "3fa302971bac7927dbd70206721ab0da0bfcf5e73721cfee9a383b4a0fb14d2e"}

DATASET_MAP = {"ARKitScenes": "arkitscenes", "ScanNetPPv2": "scannetpp", "ScanNetv2": "scannet",
               "MultiScan": "multiscan", "3RScan": "3rscan"}
TYPE_MAP = {
    "object_counting_single": "object_counting",
    "object_counting_multiple": "object_counting",
    "object_size_estimation": "object_size_estimation",
    "object_abs_distance": "object_abs_distance",
    "object_rel_distance_closest": "object_rel_distance",
    "object_rel_distance_farthest": "object_rel_distance",
    "object_rel_direction_forward_easy": "object_rel_direction_easy",
    "object_rel_direction_backward_easy": "object_rel_direction_easy",
    "object_rel_direction_forward_hard": "object_rel_direction_hard",
    "object_rel_direction_backward_hard": "object_rel_direction_hard",
    "route_planning": "route_planning",
    "room_size_estimation_single": "room_size_estimation",
    "room_size_estimation_multiple": "room_size_estimation",
}


def build_items(rows: list[dict]) -> tuple[list[dict], dict[str, str]]:
    items, types = [], {}
    for r in rows:
        opts = r["options"] if isinstance(r["options"], list) else None
        items.append({"id": int(r["id"]), "dataset": DATASET_MAP[r["dataset"]],
                      "scene_name": str(r["scene_id"]), "question_type": TYPE_MAP[r["question_type"]],
                      "question": r["question"], "ground_truth": str(r["ground_truth"]),
                      "options": opts})
        types[str(r["id"])] = r["question_type"]
    C.validate_items(items)
    return items, types


def manifest(name: str, items: list[dict]) -> dict:
    videos = C.sorted_video_keys(items)
    return {"name": name, "source": SOURCE_LABEL, "videos": videos,
            "stats": {"n_items": len(items), "n_videos": len(videos)}, "items": items}


def read_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def read_tiny_ids(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def video_source(arg: str, src: Path) -> C.Source | None:
    """video.zip, or a directory that holds ``all_frame/<scene_id>.mp4``."""
    cands = [Path(arg)] if arg else [src / VIDEO_ZIP, src / "vid", src]
    for c in cands:
        if c.is_file():
            return C.Source(c)
        if c.is_dir() and (c / "all_frame").is_dir() and any((c / "all_frame").glob("*.mp4")):
            return C.Source(c)
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/revsi/hf", help="directory with the ReVSI files")
    ap.add_argument("--out", default="data/revsi", help="where manifests and videos/ are written")
    ap.add_argument("--download", action="store_true",
                    help="fetch missing files from the Hugging Face Hub at the pinned revision "
                         "(video.zip, 4.9 GB, only when videos are wanted)")
    ap.add_argument("--revision", default=HF_REVISION)
    ap.add_argument("--full", action="store_true", help="also write the 6,808-question manifest")
    ap.add_argument("--no-videos", action="store_true", help="write the manifests only")
    ap.add_argument("--videos-src", default="",
                    help="video.zip or a directory holding all_frame/<scene_id>.mp4 "
                         "(default: <src>/video.zip, then <src>/vid, then <src>)")
    ap.add_argument("--link", action="store_true", help="symlink instead of copying (directory source)")
    ap.add_argument("--verify-zip", action="store_true", help="check video.zip's sha256")
    ap.add_argument("--allow-source-mismatch", action="store_true",
                    help="continue when the question files are not the pinned ones")
    a = ap.parse_args(argv)

    src, out = Path(a.src), Path(a.out)
    if a.download:
        for name in (PARQUET, TINY_IDS):
            if not (src / name).exists():
                C.hf_fetch(HF_REPO, name, a.revision, src)
        if not a.no_videos and not a.videos_src and video_source("", src) is None:
            C.hf_fetch(HF_REPO, VIDEO_ZIP, a.revision, src)
    for name in (PARQUET, TINY_IDS):
        if not (src / name).exists():
            raise SystemExit(f"{src / name} not found (download it, or pass --download)")
        C.check_sha256(src / name, SHA256[name], name, a.allow_source_mismatch)

    items, types = build_items(read_rows(src / PARQUET))
    tiny = read_tiny_ids(src / TINY_IDS)
    unknown = tiny - {str(it["id"]) for it in items}
    if unknown:
        raise SystemExit(f"{len(unknown)} Tiny ids are not in the all-frame subset, e.g. {sorted(unknown)[:5]}")
    selected = {TINY_NAME: [it for it in items if str(it["id"]) in tiny]}
    if a.full:
        selected[FULL_NAME] = items

    print("manifests:")
    written = []
    for name, sel in selected.items():
        m = manifest(name, sel)
        C.write_json(out / f"{name}.json", m, indent=1)
        C.report_digest(name, sel, EXPECTED_ITEMS_SHA256.get(name))
        written.append(m)
        print(f"  wrote {out / (name + '.json')} ({m['stats']})")
    C.write_json(out / "revsi_types.json", types)
    if a.no_videos:
        return 0

    vsrc = video_source(a.videos_src, src)
    if vsrc is None:
        raise SystemExit(f"no {VIDEO_ZIP} or extracted all_frame/ videos found (see --videos-src)")
    if vsrc.path.is_file():
        if vsrc.path.stat().st_size != VIDEO_ZIP_SIZE:
            print(f"  WARNING: {vsrc.path} is {vsrc.path.stat().st_size} bytes, the pinned "
                  f"{VIDEO_ZIP} is {VIDEO_ZIP_SIZE}", file=sys.stderr)
        if a.verify_zip:
            C.check_sha256(vsrc.path, SHA256[VIDEO_ZIP], VIDEO_ZIP)
    keys = sorted({v for m in written for v in m["videos"]})
    counts, missing = {"present": 0, "written": 0, "linked": 0}, []
    for key in keys:
        ds, scene = key.split("/")
        rel = f"all_frame/{scene}.mp4"
        if not vsrc.exists(rel):
            missing.append(key)
            continue
        counts[vsrc.install(rel, out / "videos" / ds / f"{scene}.mp4", link=a.link)] += 1
    print(f"  videos: {counts['present']} already present, {counts['written']} written, "
          f"{counts['linked']} linked, {len(missing)} missing")
    if missing:
        print(f"  missing videos, e.g. {missing[:5]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
