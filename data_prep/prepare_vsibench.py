#!/usr/bin/env python3
"""Build the VSI-Bench manifests (full 5,130 and Debiased 2,362 questions) and lay out the test videos.

Source: Hugging Face ``nyu-visionx/VSI-Bench`` (annotations Apache-2.0) at ``HF_REVISION``. Writes
``vsi-full5130.json``, ``vsi-debiased2362.json`` and ``videos/<dataset>/<scene_name>.mp4`` under ``--out``;
``--ablation-subset`` also writes ``deb_s1000.json``.

  python data_prep/prepare_vsibench.py --src data/vsi/hf --out data/vsi --download
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                                         # noqa: E402

HF_REPO = "nyu-visionx/VSI-Bench"
HF_REVISION = "3a6a1cf9ac54c403509b15260897cc6ddc41b408"
DATASETS = ("arkitscenes", "scannet", "scannetpp")

# sha256 at HF_REVISION (for the zips, the Hub's LFS hashes).
SHA256 = {
    "test.jsonl": "aa3ff8cc2010e555f4f865ff96483812ec0b275005b68562f53bb114ad4db9db",
    "pruned_ids.txt": "76fc941f75956f7d3796ae017d2ec06a7eb4c447862624ca27e09c9eb58ae9e9",
    "test_debiased.parquet": "dd4fcb087f724652f9f178af4ff6ebf2be1eb11bf7ffba51ce2b8396329ee9e1",
    "arkitscenes.zip": "005232fa20ccfa287255ca96c4d0c0c0863c24bdc1a40a89165b75f509bf4907",
    "scannet.zip": "787b0c061bde5c1f5e076012c1239340fdb1330787c644977c7cad5cdbe1d548",
    "scannetpp.zip": "164b2314107e070c7d8a652897404904adf36a8868c2293be04382727d9a19be",
}
ZIP_SIZES = {"arkitscenes.zip": 1812227830, "scannet.zip": 2885230719, "scannetpp.zip": 1030992424}

FULL_NAME = "vsi-full5130"
DEBIASED_NAME = "vsi-debiased2362"
# C.items_digest of the manifests used for the paper.
EXPECTED_ITEMS_SHA256 = {
    FULL_NAME: "5313c2b588867a32b7a54e085efc4445a55c10df3046e5a678fd0a1414d62655",
    DEBIASED_NAME: "532c4efdbef1358691cfe15e491faf522f79866b334a890485a5027948fc6100",
}
ABLATION_NAME = "deb_s1000"
ABLATION_TITLE = "VSI-Debiased stratified ablation subset (seed 0)"
ABLATION_PER_TYPE = 125
ABLATION_REL_DIR = {"object_rel_direction_easy": 42, "object_rel_direction_medium": 42,
                    "object_rel_direction_hard": 41}
EXPECTED_ITEMS_SHA256[ABLATION_NAME] = "11656a0ba87360dba89d7636fdcb3eb412d8bcc99a822e04ece3df3f86927d22"
# Provenance labels recorded in the manifests.
DEFAULT_SOURCE_LABEL = "data/vsi/test.jsonl"
DEFAULT_SUBSET_OF_LABEL = "data/vsi/vsi-full5130.json"
DEFAULT_ABLATION_SOURCE_LABEL = "data/vsi/vsi-debiased2362.json"


def parse_test_jsonl(raw: bytes) -> list[dict]:
    items = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        items.append({"id": d["id"], "dataset": d["dataset"], "scene_name": str(d["scene_name"]),
                      "question_type": d["question_type"], "question": d["question"],
                      "ground_truth": str(d["ground_truth"]), "options": d.get("options")})
    C.validate_items(items)
    return items


def build_full(raw: bytes, source_label: str = DEFAULT_SOURCE_LABEL) -> dict:
    items = parse_test_jsonl(raw)
    videos = C.sorted_video_keys(items)
    return {"name": FULL_NAME, "source_file": source_label, "source_sha256": C.sha256_bytes(raw),
            "videos": videos, "stats": {"n_items": len(items), "n_videos": len(videos)},
            "items": items}


def build_debiased(full: dict, keep_ids: set[int],
                   subset_of_label: str = DEFAULT_SUBSET_OF_LABEL) -> dict:
    items = [it for it in full["items"] if it["id"] in keep_ids]
    missing = keep_ids - {it["id"] for it in items}
    if missing:
        raise SystemExit(f"{len(missing)} Debiased ids are not in test.jsonl, e.g. {sorted(missing)[:5]}")
    used = set(C.sorted_video_keys(items))
    videos = [v for v in full["videos"] if v in used]
    return {"name": DEBIASED_NAME, "source_file": full["source_file"],
            "source_sha256": full["source_sha256"], "videos": videos,
            "stats": {"n_items": len(items), "n_videos": len(videos)},
            "items": items, "subset_of": subset_of_label}


def build_ablation_subset(items: list[dict], seed: int = 0) -> list[dict]:
    """The 989-question stratified Debiased subset of the ablations: 125 per type (relative direction 42/42/41).

    Each type's sample is split into two alternating halves; within each half the types are interleaved.
    """
    by_type: dict[str, list[dict]] = {}
    for it in items:
        by_type.setdefault(it["question_type"], []).append(it)
    rng = random.Random(seed)
    picked = {}
    for qt in sorted(by_type):
        pool = sorted(by_type[qt], key=lambda it: str(it["id"]))
        picked[qt] = rng.sample(pool, min(ABLATION_REL_DIR.get(qt, ABLATION_PER_TYPE), len(pool)))

    def interleave(groups: dict[str, list[dict]]) -> list[dict]:
        groups = {qt: list(v) for qt, v in groups.items()}
        order = []
        while any(groups.values()):
            for qt in sorted(groups):
                if groups[qt]:
                    order.append(groups[qt].pop(0))
        return order

    return (interleave({qt: v[0::2] for qt, v in picked.items()})
            + interleave({qt: v[1::2] for qt, v in picked.items()}))


def ids_from_pruned(path: Path, all_ids: list[int]) -> set[int]:
    pruned = set(path.read_text().splitlines())
    return {i for i in all_ids if str(i) not in pruned}


def ids_from_parquet(path: Path, by_id: dict[int, dict]) -> set[int]:
    """Ids of test_debiased.parquet, after checking each row against test.jsonl."""
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    ids = set()
    for r in rows:
        if r.get("pruned"):
            raise SystemExit(f"{path}: row {r['id']} has pruned=True")
        it = by_id.get(r["id"])
        if it is None:
            raise SystemExit(f"{path}: id {r['id']} is not in test.jsonl")
        opts = list(r["options"]) if r["options"] is not None else None
        same = all(str(r[k]) == it[k] for k in ("dataset", "scene_name", "question_type",
                                               "question", "ground_truth"))
        if not same or opts != it["options"]:
            raise SystemExit(f"{path}: row {r['id']} differs from test.jsonl")
        ids.add(r["id"])
    if len(ids) != len(rows):
        raise SystemExit(f"{path}: duplicate ids")
    return ids


def debiased_ids(src: Path, full: dict) -> set[int]:
    by_id = {it["id"]: it for it in full["items"]}
    pq_path, pr_path = src / "test_debiased.parquet", src / "pruned_ids.txt"
    from_pq = from_pr = None
    if pq_path.exists():
        try:
            from_pq = ids_from_parquet(pq_path, by_id)
        except ImportError:
            print("  pyarrow not installed; using pruned_ids.txt for the Debiased ids")
    if pr_path.exists():
        from_pr = ids_from_pruned(pr_path, list(by_id))
    if from_pq is None and from_pr is None:
        raise SystemExit(f"need {pq_path.name} (with pyarrow) or {pr_path.name} in {src}")
    if from_pq is not None and from_pr is not None and from_pq != from_pr:
        raise SystemExit(f"{pq_path.name} and {pr_path.name} disagree on "
                         f"{len(from_pq ^ from_pr)} ids")
    how = " and ".join(n for n, s in ((pq_path.name, from_pq), (pr_path.name, from_pr)) if s is not None)
    keep = from_pq if from_pq is not None else from_pr
    print(f"  Debiased ids: {len(keep)} (from {how})")
    return keep


def layout_videos(keys: list[str], out_videos: Path, zips_dir: Path | None,
                  videos_from: Path | None, link: bool) -> list[str]:
    """Copy or link each needed video to ``out_videos/<dataset>/<scene>.mp4``; returns the missing keys."""
    sources: dict[str, C.Source] = {}
    for ds in DATASETS:
        if videos_from is not None:
            sources[ds] = C.Source(videos_from)
        elif zips_dir is not None and (zips_dir / f"{ds}.zip").is_file():
            sources[ds] = C.Source(zips_dir / f"{ds}.zip")
    counts = {"present": 0, "written": 0, "linked": 0}
    missing = []
    for key in keys:
        ds = key.split("/")[0]
        src, rel = sources.get(ds), f"{key}.mp4"
        if src is None or not src.exists(rel):
            missing.append(key)
            continue
        counts[src.install(rel, out_videos / rel, link=link)] += 1
    print(f"  videos: {counts['present']} already present, {counts['written']} written, "
          f"{counts['linked']} linked, {len(missing)} missing")
    return missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/vsi/hf",
                    help="directory with the VSI-Bench files (test.jsonl, pruned_ids.txt, "
                         "test_debiased.parquet, the three video zips)")
    ap.add_argument("--out", default="data/vsi", help="where manifests and videos/ are written")
    ap.add_argument("--download", action="store_true",
                    help="fetch missing source files from the Hugging Face Hub at the pinned revision")
    ap.add_argument("--revision", default=HF_REVISION)
    ap.add_argument("--no-videos", action="store_true", help="write the manifests only")
    ap.add_argument("--videos-from", default="",
                    help="use already extracted videos at <dir>/<dataset>/<scene>.mp4 instead of the zips")
    ap.add_argument("--link", action="store_true", help="with --videos-from: symlink instead of copying")
    ap.add_argument("--verify-zips", action="store_true",
                    help="check the zips' sha256 against the pinned values (reads 5.7 GB)")
    ap.add_argument("--source-label", default=DEFAULT_SOURCE_LABEL,
                    help="value recorded in the manifests' source_file field")
    ap.add_argument("--subset-of-label", default=DEFAULT_SUBSET_OF_LABEL,
                    help="value recorded in the Debiased manifest's subset_of field")
    ap.add_argument("--allow-source-mismatch", action="store_true",
                    help="continue when the source files are not the pinned ones")
    ap.add_argument("--ablation-subset", action="store_true",
                    help="also write deb_s1000.json, the stratified Debiased subset of the ablations")
    ap.add_argument("--ablation-source-label", default=DEFAULT_ABLATION_SOURCE_LABEL,
                    help="value recorded in deb_s1000.json's source field")
    a = ap.parse_args(argv)

    src, out = Path(a.src), Path(a.out)
    want_zips = not a.no_videos and not a.videos_from
    if a.download:
        names = ["test.jsonl", "pruned_ids.txt", "test_debiased.parquet"]
        names += [f"{ds}.zip" for ds in DATASETS] if want_zips else []
        for name in names:
            if not (src / name).exists():
                C.hf_fetch(HF_REPO, name, a.revision, src)

    test_jsonl = src / "test.jsonl"
    if not test_jsonl.exists():
        raise SystemExit(f"{test_jsonl} not found (download it, or pass --download)")
    raw = test_jsonl.read_bytes()
    if C.sha256_bytes(raw) != SHA256["test.jsonl"]:
        C.check_sha256(test_jsonl, SHA256["test.jsonl"], "test.jsonl", a.allow_source_mismatch)

    print("manifests:")
    full = build_full(raw, a.source_label)
    C.write_json(out / f"{FULL_NAME}.json", full, indent=1)
    C.report_digest(FULL_NAME, full["items"], EXPECTED_ITEMS_SHA256[FULL_NAME])
    deb = build_debiased(full, debiased_ids(src, full), a.subset_of_label)
    C.write_json(out / f"{DEBIASED_NAME}.json", deb, indent=1)
    C.report_digest(DEBIASED_NAME, deb["items"], EXPECTED_ITEMS_SHA256[DEBIASED_NAME])
    print(f"  wrote {out / (FULL_NAME + '.json')} ({full['stats']}) and "
          f"{out / (DEBIASED_NAME + '.json')} ({deb['stats']})")
    if a.ablation_subset:
        abl = build_ablation_subset(deb["items"])
        C.write_json(out / f"{ABLATION_NAME}.json",
                     {"name": ABLATION_TITLE, "source": a.ablation_source_label, "items": abl}, indent=1)
        C.report_digest(ABLATION_NAME, abl, EXPECTED_ITEMS_SHA256[ABLATION_NAME])
        print(f"  wrote {out / (ABLATION_NAME + '.json')} ({len(abl)} items)")

    if a.no_videos:
        return 0
    if want_zips:
        for name, size in ZIP_SIZES.items():
            p = src / name
            if p.exists() and p.stat().st_size != size:
                msg = f"{p}: {p.stat().st_size} bytes, the pinned file has {size} (incomplete download?)"
                if not a.allow_source_mismatch:
                    raise SystemExit(msg)
                print("  WARNING: " + msg, file=sys.stderr)
            if p.exists() and a.verify_zips:
                C.check_sha256(p, SHA256[name], name, a.allow_source_mismatch)
    missing = layout_videos(full["videos"], out / "videos", None if a.videos_from else src,
                            Path(a.videos_from) if a.videos_from else None, a.link)
    if missing:
        print(f"  missing videos, e.g. {missing[:5]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
