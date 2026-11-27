"""Offline tests for the data-preparation scripts.

Tests on the official files run only when they are found (defaults under data/, or VSIBENCH_SRC, MINDCUBE_SRC,
REVSI_SRC); REF_MANIFESTS compares against released manifests and FFMPEG sets the ffmpeg executable.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _common as C                                                         # noqa: E402
import build_recon_cache as BR                                              # noqa: E402
import prepare_mindcube as PM                                               # noqa: E402
import prepare_revsi as PR                                                  # noqa: E402
import prepare_vsibench as PV                                               # noqa: E402

FILE_SHA256 = {
    "vsi-full5130.json": "6f07a593629fca1b5867836b7c8f5119700e4cec6ef90bc05ec54d2f53b29581",
    "mc_tiny1050.json": "ddd63af6c879d6cae6cbd9f4946c69571d2c6f1cec460045e5247f536926ab72",
    "mc_idmap.json": "7c61bd95084f34e7308c07db525103ca1e3753d08d6b7a64e71737e87af54155",
    "revsi-tiny1092.json": "afc9c47e552390c39f571989eb94fb05220d38fdb7792f2c6511c0ddbe2bb19d",
}
# Digests of the released manifests without their machine-specific subset_of / source fields (indent=1).
DEBIASED_WITHOUT_SUBSET_OF_SHA256 = "7578f4f35a8ab96c1e4be8b48785b76ed0184db83974393fee655d8fa989ca8e"
ABLATION_WITHOUT_SOURCE_SHA256 = "d5669de5170e111bf27cf0540b25c244f4e61413382f702390d3361943d5d9a5"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def env_path(var: str, default: str) -> Path:
    """``$var``, else ``default`` under the current directory, else under the repository root."""
    if os.environ.get(var):
        return Path(os.environ[var])
    return Path(default) if Path(default).exists() else HERE.parent / default


def ref_file(name: str) -> Path:
    d = os.environ.get("REF_MANIFESTS")
    if not d or not (Path(d) / name).is_file():
        pytest.skip(f"set REF_MANIFESTS to a directory holding {name}")
    return Path(d) / name


def have(module: str) -> bool:
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def recon_or_skip():
    try:
        return C.import_recon()
    except SystemExit:
        pytest.skip("the repository's svh package is not importable")


def ffmpeg_or_skip() -> str:
    try:
        return PM.find_ffmpeg(os.environ.get("FFMPEG", ""))
    except SystemExit as exc:
        pytest.skip(str(exc))


def vsi_src() -> Path:
    src = env_path("VSIBENCH_SRC", "data/vsi/hf")
    if not (src / "test.jsonl").is_file():
        pytest.skip("set VSIBENCH_SRC to the directory holding VSI-Bench's test.jsonl")
    return src


@pytest.fixture(scope="module")
def vsi_out(tmp_path_factory):
    src = vsi_src()
    out = tmp_path_factory.mktemp("vsi")
    assert PV.main(["--src", str(src), "--out", str(out), "--no-videos", "--ablation-subset"]) == 0
    return src, out


def test_vsibench_full_manifest_is_byte_identical(vsi_out):
    _, out = vsi_out
    assert sha(out / "vsi-full5130.json") == FILE_SHA256["vsi-full5130.json"]
    d = json.loads((out / "vsi-full5130.json").read_text())
    assert d["stats"] == {"n_items": 5130, "n_videos": 288}
    assert d["source_sha256"] == PV.SHA256["test.jsonl"]


def test_vsibench_debiased_manifest_matches_reference(vsi_out):
    _, out = vsi_out
    d = json.loads((out / "vsi-debiased2362.json").read_text())
    assert list(d) == ["name", "source_file", "source_sha256", "videos", "stats", "items", "subset_of"]
    assert d["subset_of"] == PV.DEFAULT_SUBSET_OF_LABEL
    d.pop("subset_of")
    assert hashlib.sha256(json.dumps(d, indent=1).encode()).hexdigest() == DEBIASED_WITHOUT_SUBSET_OF_SHA256
    assert d["stats"] == {"n_items": 2362, "n_videos": 274}
    full = {it["id"]: it for it in json.loads((out / "vsi-full5130.json").read_text())["items"]}
    assert all(full[it["id"]] == it for it in d["items"])


def test_vsibench_ablation_subset_matches_reference(vsi_out):
    _, out = vsi_out
    d = json.loads((out / "deb_s1000.json").read_text())
    assert list(d) == ["name", "source", "items"] and d["source"] == PV.DEFAULT_ABLATION_SOURCE_LABEL
    d.pop("source")
    assert hashlib.sha256(json.dumps(d, indent=1).encode()).hexdigest() == ABLATION_WITHOUT_SOURCE_SHA256
    types = [it["question_type"] for it in d["items"]]
    assert len(types) == 989 and types.count("route_planning") == 114
    assert types.count("object_rel_direction_hard") == 41 and types.count("object_counting") == 125
    deb = {it["id"]: it for it in json.loads((out / "vsi-debiased2362.json").read_text())["items"]}
    assert all(deb[it["id"]] == it for it in d["items"])


def test_vsibench_debiased_id_sources_agree():
    src = vsi_src()
    if not ((src / "pruned_ids.txt").is_file() and (src / "test_debiased.parquet").is_file()
            and have("pyarrow")):
        pytest.skip("needs pruned_ids.txt, test_debiased.parquet and pyarrow")
    full = PV.build_full((src / "test.jsonl").read_bytes())
    by_id = {it["id"]: it for it in full["items"]}
    from_parquet = PV.ids_from_parquet(src / "test_debiased.parquet", by_id)
    from_pruned = PV.ids_from_pruned(src / "pruned_ids.txt", list(by_id))
    assert from_parquet == from_pruned and len(from_parquet) == 2362


def test_vsibench_zips_hold_every_test_video():
    src = vsi_src()
    zips = {ds: src / f"{ds}.zip" for ds in PV.DATASETS}
    if not all(p.is_file() for p in zips.values()):
        pytest.skip("the three video zips are not in VSIBENCH_SRC")
    for ds, p in zips.items():
        assert p.stat().st_size == PV.ZIP_SIZES[p.name]
    full = PV.build_full((src / "test.jsonl").read_bytes())
    names = {ds: set(zipfile.ZipFile(p).namelist()) for ds, p in zips.items()}
    missing = [k for k in full["videos"] if f"{k}.mp4" not in names[k.split('/')[0]]]
    assert not missing


def test_vsibench_against_reference_files(vsi_out, tmp_path):
    src, out = vsi_out
    assert (out / "vsi-full5130.json").read_bytes() == ref_file("vsi-full5130.json").read_bytes()
    ref = ref_file("vsi-debiased2362.json")
    label = json.loads(ref.read_text())["subset_of"]
    assert PV.main(["--src", str(src), "--out", str(tmp_path), "--no-videos",
                    "--subset-of-label", label]) == 0
    assert (tmp_path / "vsi-debiased2362.json").read_bytes() == ref.read_bytes()
    abl = os.environ.get("REF_MANIFESTS") and Path(os.environ["REF_MANIFESTS"]) / "deb_s1000.json"
    if abl and abl.is_file():
        label = json.loads(abl.read_text())["source"]
        assert PV.main(["--src", str(src), "--out", str(tmp_path), "--no-videos", "--ablation-subset",
                        "--ablation-source-label", label]) == 0
        assert (tmp_path / "deb_s1000.json").read_bytes() == abl.read_bytes()


def mindcube_src() -> Path:
    src = env_path("MINDCUBE_SRC", "data/mindcube/hf")
    try:
        PM.open_source(src)
    except SystemExit:
        pytest.skip("set MINDCUBE_SRC to MindCube's data.zip or an extracted copy")
    return src


@pytest.fixture(scope="module")
def mc_out(tmp_path_factory):
    src = mindcube_src()
    out = tmp_path_factory.mktemp("mindcube")
    assert PM.main(["--src", str(src), "--out", str(out), "--no-videos"]) == 0
    return out


def test_mindcube_manifest_and_idmap_are_byte_identical(mc_out):
    assert sha(mc_out / "mc_tiny1050.json") == FILE_SHA256["mc_tiny1050.json"]
    assert sha(mc_out / "mc_idmap.json") == FILE_SHA256["mc_idmap.json"]
    items = json.loads((mc_out / "mc_tiny1050.json").read_text())["items"]
    idmap = json.loads((mc_out / "mc_idmap.json").read_text())
    assert len(items) == 1050 and len({it["scene_name"] for it in items}) == 408
    assert [str(it["id"]) for it in items] == list(idmap)
    settings = [v["setting"] for v in idmap.values()]
    assert {s: settings.count(s) for s in set(settings)} == {"among": 600, "around": 250, "rotation": 200}


def test_mindcube_against_reference_files(mc_out):
    assert (mc_out / "mc_tiny1050.json").read_bytes() == ref_file("mc_tiny1050.json").read_bytes()
    ref = json.loads(ref_file("mc_idmap.json").read_text())
    ours = json.loads((mc_out / "mc_idmap.json").read_text())
    # The reference also lists unreleased development ids (32000000+).
    tiny = {k: v for k, v in ref.items() if PM.ID_BASE <= int(k) < PM.ID_BASE + 1_000_000}
    assert list(ours.items()) == list(tiny.items())


def revsi_src() -> Path:
    src = env_path("REVSI_SRC", "data/revsi/hf")
    if not ((src / PR.PARQUET).is_file() and (src / PR.TINY_IDS).is_file()):
        pytest.skip("set REVSI_SRC to the directory holding ReVSI's all_frame parquet and metadata")
    if not have("pyarrow"):
        pytest.skip("needs pyarrow")
    return src


def test_revsi_tiny_manifest_is_byte_identical(tmp_path):
    src = revsi_src()
    assert PR.main(["--src", str(src), "--out", str(tmp_path), "--no-videos"]) == 0
    assert sha(tmp_path / "revsi-tiny1092.json") == FILE_SHA256["revsi-tiny1092.json"]
    d = json.loads((tmp_path / "revsi-tiny1092.json").read_text())
    assert d["stats"] == {"n_items": 1093, "n_videos": 308}
    assert {k.split("/")[0] for k in d["videos"]} == {"3rscan", "arkitscenes", "multiscan", "scannet", "scannetpp"}
    if os.environ.get("REF_MANIFESTS"):
        assert (tmp_path / "revsi-tiny1092.json").read_bytes() == ref_file("revsi-tiny1092.json").read_bytes()


def _write_zip(path: Path, members: dict[str, bytes], dirs=()) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for d in dirs:
            zf.writestr(d, b"")
        for name, data in members.items():
            zf.writestr(name, data)


def _vsi_rows():
    return [
        {"id": 0, "dataset": "arkitscenes", "scene_name": "111", "question_type": "object_counting",
         "question": "How many chair(s) are in this room?", "ground_truth": "4", "options": None},
        {"id": 2, "dataset": "scannet", "scene_name": "scene0001_00", "question_type": "route_planning",
         "question": "Which route?", "ground_truth": "B", "options": ["A. left", "B. right"]},
        {"id": 5, "dataset": "arkitscenes", "scene_name": "111", "question_type": "room_size_estimation",
         "question": "How big is the room?", "ground_truth": "21.5", "options": None},
        {"id": 7, "dataset": "scannetpp", "scene_name": "0a1b2c3d4e", "question_type": "object_rel_direction_easy",
         "question": "Left or right?", "ground_truth": "A", "options": ["A. left", "B. right"]},
    ]


def _vsi_src(tmp: Path) -> tuple[Path, dict]:
    src = tmp / "hf"
    src.mkdir()
    rows = _vsi_rows()
    (src / "test.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    (src / "pruned_ids.txt").write_text("2\n5")
    videos = {"arkitscenes/111.mp4": os.urandom(3000), "scannet/scene0001_00.mp4": os.urandom(2000),
              "scannetpp/0a1b2c3d4e.mp4": os.urandom(1000)}
    _write_zip(src / "arkitscenes.zip", {"arkitscenes/111.mp4": videos["arkitscenes/111.mp4"]}, ["arkitscenes/"])
    _write_zip(src / "scannet.zip", {"scannet/scene0001_00.mp4": videos["scannet/scene0001_00.mp4"],
                                     "scannet/scene0999_00.mp4": b"unused"})
    _write_zip(src / "scannetpp.zip", {"scannetpp/0a1b2c3d4e.mp4": videos["scannetpp/0a1b2c3d4e.mp4"]})
    if have("pyarrow"):
        import pyarrow as pa
        import pyarrow.parquet as pq
        kept = [dict(r, pruned=False) for r in rows if r["id"] not in (2, 5)]
        pq.write_table(pa.Table.from_pylist(kept), src / "test_debiased.parquet")
    return src, videos


def test_vsibench_synthetic_end_to_end(tmp_path, capsys):
    src, videos = _vsi_src(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(SystemExit):                     # not the pinned test.jsonl
        PV.main(["--src", str(src), "--out", str(out), "--no-videos"])
    args = ["--src", str(src), "--out", str(out), "--allow-source-mismatch"]
    assert PV.main(args) == 0
    full = json.loads((out / "vsi-full5130.json").read_text())
    deb = json.loads((out / "vsi-debiased2362.json").read_text())
    assert [it["id"] for it in full["items"]] == [0, 2, 5, 7]
    assert full["videos"] == ["arkitscenes/111", "scannet/scene0001_00", "scannetpp/0a1b2c3d4e"]
    assert full["source_file"] == PV.DEFAULT_SOURCE_LABEL
    assert full["source_sha256"] == sha(src / "test.jsonl")
    assert [it["id"] for it in deb["items"]] == [0, 7]
    assert deb["videos"] == ["arkitscenes/111", "scannetpp/0a1b2c3d4e"]
    assert deb["stats"] == {"n_items": 2, "n_videos": 2}
    for rel, data in videos.items():
        assert (out / "videos" / rel).read_bytes() == data
    assert not (out / "videos" / "scannet" / "scene0999_00.mp4").exists()
    capsys.readouterr()
    assert PV.main(args) == 0                                                # resumes
    assert "3 already present" in capsys.readouterr().out
    linked = tmp_path / "linked"
    assert PV.main(["--src", str(src), "--out", str(linked), "--allow-source-mismatch",
                    "--videos-from", str(out / "videos"), "--link"]) == 0
    assert (linked / "videos" / "arkitscenes" / "111.mp4").is_symlink()
    try:
        from svh.bench.vsi import load_manifest
    except ImportError:
        return
    assert [i.video_key for i in load_manifest(out / "vsi-debiased2362.json")] == ["arkitscenes/111",
                                                                                 "scannetpp/0a1b2c3d4e"]


def test_vsibench_disagreeing_debiased_sources_are_rejected(tmp_path):
    if not have("pyarrow"):
        pytest.skip("needs pyarrow")
    src, _ = _vsi_src(tmp_path)
    (src / "pruned_ids.txt").write_text("2")
    with pytest.raises(SystemExit, match="disagree"):
        PV.main(["--src", str(src), "--out", str(tmp_path / "o"), "--no-videos", "--allow-source-mismatch"])


def test_validate_items_rejects_extra_keys():
    good = _vsi_rows()[0]
    C.validate_items([good])
    with pytest.raises(ValueError):
        C.validate_items([dict(good, setting="among")])
    with pytest.raises(ValueError):
        C.validate_items([good, dict(good)])


def test_mindcube_option_split():
    q = ("Based on these two images: from image 1, what is to the left of the sofa? "
         "A. TV B. Wooden dining table C. Lamp D. Window")
    stem, opts = PM.split_options(q)
    assert stem.endswith("of the sofa?")
    assert opts == ["A. TV", "B. Wooden dining table", "C. Lamp", "D. Window"]
    assert PM.split_options("No options here.") is None
    assert PM.split_options("Pick one. A. only") is None
    assert PM.setting("around_abc_q1") == "around" and PM.setting("among_group1_q0") == "among"
    assert PM.video_name(["a.png", "b.png"]) == "mc_" + hashlib.sha1(b"a.png|b.png").hexdigest()[:12]


def _mindcube_tree(root: Path) -> list[dict]:
    from PIL import Image
    rng = np.random.default_rng(0)
    data = root / "data"
    imgs = {
        "other_all_image/among/g1/front_001.png": ("RGB", "PNG"),
        "other_all_image/among/g1/left_002.jpg": ("RGB", "JPEG"),
        "other_all_image/among/g1/back_003.png": ("RGBA", "PNG"),
        "other_all_image/among/g1/right_004.png": ("RGB", "PNG"),
        "other_all_image/around/g2/1_frame.png": ("RGB", "PNG"),
        "other_all_image/around/g2/2_frame.png": ("RGB", "PNG"),
    }
    for rel, (mode, fmt) in imgs.items():
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        arr = rng.integers(0, 256, (47, 63, 4 if mode == "RGBA" else 3), dtype=np.uint8)
        Image.fromarray(arr, mode).save(p, fmt)
    among = list(imgs)[:4]
    around = list(imgs)[4:]
    rows = [
        {"id": "among_group1_q0_1_1", "images": among, "gt_answer": "B",
         "question": "Based on these four images: what is behind the chair? A. TV B. Sofa C. Table D. Lamp"},
        {"id": "around_g2_q1", "images": around, "gt_answer": "A",
         "question": "Which way did I move from the first view to the second? A. Directly left B. Directly right"},
        {"id": "rotation_g1_q2", "images": among, "gt_answer": "C",
         "question": "After turning, what is in front of you? A. TV B. Sofa C. Table"},
    ]
    (data / "raw").mkdir(parents=True, exist_ok=True)
    (data / PM.TINY_JSONL).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def test_mindcube_synthetic_manifest_from_dir_and_zip(tmp_path):
    rows = _mindcube_tree(tmp_path / "tree")
    out_dir, out_zip = tmp_path / "a", tmp_path / "b"
    assert PM.main(["--src", str(tmp_path / "tree"), "--out", str(out_dir), "--no-videos",
                    "--allow-source-mismatch"]) == 0
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as zf:
        for p in sorted((tmp_path / "tree").rglob("*")):
            zf.write(p, p.relative_to(tmp_path / "tree").as_posix())
    assert PM.main(["--src", str(tmp_path), "--out", str(out_zip), "--no-videos",
                    "--allow-source-mismatch"]) == 0
    for name in ("mc_tiny1050.json", "mc_idmap.json"):
        assert (out_dir / name).read_bytes() == (out_zip / name).read_bytes()
    m = json.loads((out_dir / "mc_tiny1050.json").read_text())
    idmap = json.loads((out_dir / "mc_idmap.json").read_text())
    assert [it["id"] for it in m["items"]] == [31000000, 31000001, 31000002]
    assert m["items"][1]["options"] == ["A. Directly left", "B. Directly right"]
    assert m["items"][0]["scene_name"] == m["items"][2]["scene_name"] == PM.video_name(rows[0]["images"])
    assert [v["setting"] for v in idmap.values()] == ["among", "around", "rotation"]
    assert [v["n_views"] for v in idmap.values()] == [4, 2, 4]
    assert idmap["31000001"]["mindcube_id"] == "around_g2_q1"


def test_mindcube_synthetic_videos_are_lossless_one_fps(tmp_path):
    ffmpeg = ffmpeg_or_skip()
    import cv2
    from PIL import Image
    rows = _mindcube_tree(tmp_path / "tree")
    out = tmp_path / "out"
    args = ["--src", str(tmp_path / "tree"), "--out", str(out), "--allow-source-mismatch",
            "--ffmpeg", ffmpeg, "--workers", "2"]
    assert PM.main(args) == 0
    vids = sorted((out / "videos" / "mindcube").glob("*.mp4"))
    assert len(vids) == 2
    for r in rows[:2]:
        path = out / "videos" / "mindcube" / f"{PM.video_name(r['images'])}.mp4"
        cap = cv2.VideoCapture(str(path))
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(1.0)
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(r["images"])
        for rel in r["images"]:
            ok, frame = cap.read()
            src = np.asarray(Image.open(tmp_path / "tree" / "data" / rel).convert("RGB"))
            assert ok and np.array_equal(frame[:, :, ::-1], src)
        cap.release()
    try:
        from svh.tools.frames import FrameStore
    except ImportError:
        return
    store = FrameStore(out / "videos")
    key = f"mindcube/{PM.video_name(rows[0]['images'])}"
    assert store.info(key).n_frames == 4 and store.info(key).fps == pytest.approx(1.0)
    assert [store.frame(key, timestamp=k - 1)["frame_index"] for k in (1, 2, 3, 4)] == [0, 1, 2, 3]
    mtimes = [p.stat().st_mtime_ns for p in vids]
    assert PM.main(args) == 0                                                # resumes
    assert [p.stat().st_mtime_ns for p in vids] == mtimes


def test_mindcube_mixed_view_sizes_are_rejected(tmp_path):
    ffmpeg = ffmpeg_or_skip()
    from PIL import Image
    with pytest.raises(ValueError, match="differ in size"):
        PM.encode_views([Image.new("RGB", (10, 8)), Image.new("RGB", (12, 8))], tmp_path / "x.mp4", ffmpeg)
    assert not (tmp_path / "x.mp4").exists()


def test_revsi_synthetic_end_to_end(tmp_path):
    if not have("pyarrow"):
        pytest.skip("needs pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq
    src, out = tmp_path / "hf", tmp_path / "out"
    rows = [
        dict(id=1, dataset="ARKitScenes", scene_id="41069021", question_type="object_counting_single",
             question="How many chair(s) are in the scene?", ground_truth="2", options=None),
        dict(id=2, dataset="3RScan", scene_id="00d42bed-778d", question_type="object_rel_direction_backward_hard",
             question="Left or right?", ground_truth="A", options=["A. left", "B. right"]),
        dict(id=3, dataset="MultiScan", scene_id="scene_00000_00", question_type="room_size_estimation_multiple",
             question="How big?", ground_truth="12.5", options=None),
        dict(id=4, dataset="ScanNetv2", scene_id="scene0000_00", question_type="object_rel_distance_farthest",
             question="Which is farthest?", ground_truth="B", options=["A. x", "B. y"]),
    ]
    for r in rows:
        r.update(num_frames="all", queried_object_ids=[1])
    (src / "all_frame").mkdir(parents=True)
    (src / "metadata").mkdir()
    pq.write_table(pa.Table.from_pylist(rows), src / PR.PARQUET)
    (src / PR.TINY_IDS).write_text("1\n2\n3\n")
    vids = {f"all_frame/{r['scene_id']}.mp4": os.urandom(500 + r["id"]) for r in rows}
    _write_zip(src / PR.VIDEO_ZIP, {**vids, "16_frame/41069021.mp4": b"other subset"}, ["all_frame/"])
    with pytest.raises(SystemExit):                     # not the pinned question files
        PR.main(["--src", str(src), "--out", str(out)])
    assert PR.main(["--src", str(src), "--out", str(out), "--full", "--allow-source-mismatch"]) == 0
    tiny = json.loads((out / "revsi-tiny1092.json").read_text())
    assert tiny["source"] == "3dlg-hcvc/ReVSI all_frame"
    assert [(it["dataset"], it["question_type"]) for it in tiny["items"]] == [
        ("arkitscenes", "object_counting"), ("3rscan", "object_rel_direction_hard"),
        ("multiscan", "room_size_estimation")]
    assert len(json.loads((out / "revsi-full6808.json").read_text())["items"]) == 4
    assert json.loads((out / "revsi_types.json").read_text())["4"] == "object_rel_distance_farthest"
    for r in rows:
        ds = PR.DATASET_MAP[r["dataset"]]
        assert (out / "videos" / ds / f"{r['scene_id']}.mp4").read_bytes() == vids[f"all_frame/{r['scene_id']}.mp4"]


def synthetic_outputs(n=4, h=60, w=60, theta_deg=27.0, seed=0, room=(4.0, 5.0, 2.6)):
    """Pi3X-like outputs for a box room whose walls are theta_deg off the default basis."""
    rng = np.random.default_rng(seed)
    up = np.array([-0.47, -0.61, -0.64])
    up /= np.linalg.norm(up)
    e1 = np.cross(up, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    t = np.deg2rad(theta_deg)
    u, v = np.cos(t) * e1 + np.sin(t) * e2, -np.sin(t) * e1 + np.cos(t) * e2
    L, W, H = room
    floor_h = -1.5
    m = n * h * w
    face = rng.integers(0, 6, m)
    a, b = rng.random(m), rng.random(m)
    x = np.where(face == 0, 0.0, np.where(face == 1, L, a * L))
    y = np.where(face == 2, 0.0, np.where(face == 3, W, np.where(face < 2, a * W, b * W)))
    z = np.where(face == 4, 0.0, np.where(face == 5, H, b * H))
    pts = (x[:, None] * u + y[:, None] * v + (z[:, None] + floor_h) * up).reshape(n, h, w, 3)
    conf = np.full((n, h, w), 0.9, np.float32)
    poses = np.zeros((n, 4, 4), np.float32)
    for k in range(n):
        yaw = 2 * np.pi * k / n
        fwd = np.cos(yaw) * u + np.sin(yaw) * v
        ydown = -up
        xr = np.cross(ydown, fwd)
        poses[k, :3, :3] = np.stack([xr, ydown, fwd], axis=1)
        poses[k, :3, 3] = 2.0 * u + 2.5 * v + (1.5 + floor_h) * up
        poses[k, 3, 3] = 1
    return pts.astype(np.float32), conf, poses, (u, v, up)


def packed(name="v", target_n=96, **kw):
    pts, conf, poses, axes = synthetic_outputs(**kw)
    arrays, meta = BR.pack_cache(pts, conf, poses, 0.4, name=name, interval=10, fps=30.0,
                                 total=40 * 10, target_n=target_n, forward_s=1.23)
    return arrays, meta, axes


def test_recon_cache_bake_matches_load_time_alignment(tmp_path, monkeypatch):
    Recon = recon_or_skip()
    arrays, meta, (u, v, up) = packed()
    assert meta["floor"] == pytest.approx(-1.5, abs=0.02) and meta["cam_height"] == pytest.approx(1.5, abs=0.02)
    unbaked = tmp_path / "unbaked.npz"
    BR.save_cache(unbaked, dict(arrays), dict(meta))
    deg = BR.bake_alignment(arrays, meta, Recon)
    # Same result as the start-up sweep on the saved file.
    r = Recon.load(unbaked, align=False)
    assert r.align_to_room() == deg
    assert np.array_equal(r.e1.astype(np.float32), arrays["e1"]) and np.array_equal(r.e2.astype(np.float32), arrays["e2"])
    assert (meta["align_deg"], meta["footprint_wd"], meta["area_rect"]) == (
        r.meta["align_deg"], r.meta["footprint_wd"], r.meta["area_rect"])
    # The axes now run along the synthetic walls (0.5 degree sweep).
    ang = np.degrees(np.arccos(min(1.0, max(abs(float(arrays["e1"] @ u)), abs(float(arrays["e1"] @ v))))))
    assert ang < 0.6
    assert abs(float(arrays["e1"] @ up)) < 1e-5 and abs(float(arrays["e1"] @ arrays["e2"])) < 1e-5
    # A baked cache loads without running the sweep.
    baked = tmp_path / "baked.npz"
    BR.save_cache(baked, arrays, meta)

    def no_sweep(self, *a, **k):
        raise AssertionError("alignment sweep ran at load time")
    monkeypatch.setattr(Recon, "align_to_room", no_sweep)
    rb = Recon.load(baked)
    assert np.array_equal(rb.e1, arrays["e1"]) and rb.meta["align_deg"] == meta["align_deg"]
    assert rb.points.dtype == np.float16 and rb.conf.dtype == np.uint8 and rb.poses.shape == (4, 4, 4)
    assert rb.points.shape == (4, 30, 30, 3) and rb.meta["store_hw"] == [30, 30]
    assert np.allclose(rb.timestamps, np.arange(4) * 10 / 30.0)


def test_recon_cache_too_few_wall_points_records_zero(tmp_path):
    Recon = recon_or_skip()
    arrays, meta, _ = packed(n=1, h=20, w=20)
    e1 = arrays["e1"].copy()
    BR.bake_alignment(arrays, meta, Recon)
    assert meta["align_deg"] == 0.0 and np.array_equal(arrays["e1"], e1)


def test_bake_only_cli(tmp_path, capsys):
    Recon = recon_or_skip()
    arrays, meta, _ = packed()
    BR.save_cache(tmp_path / "a.npz", arrays, meta)
    BR.save_cache(tmp_path / "b.npz", *packed(theta_deg=10.0)[:2])
    assert BR.main(["--bake-only", "--out", str(tmp_path)]) == 0
    assert "baked 2 of 2" in capsys.readouterr().out
    assert BR.read_meta(tmp_path / "b.npz")["align_deg"] == pytest.approx(10.0, abs=0.5)
    assert BR.main(["--bake-only", "--out", str(tmp_path)]) == 0
    assert "baked 0 of 2" in capsys.readouterr().out
    expected = dict(meta)
    BR.bake_alignment(arrays, expected, Recon)
    assert BR.read_meta(tmp_path / "a.npz")["align_deg"] == expected["align_deg"]


class FakeOOM(Exception):
    pass


def test_worker_resumes_and_retries_after_oom(tmp_path):
    out, videos = tmp_path / "recon", tmp_path / "videos"
    keys = ["scannet/a", "scannet/b", "scannet/c", "arkitscenes/d"]
    calls = []

    def reconstruct(video, name, target_n):
        calls.append((name, target_n))
        assert video == videos / "scannet" / f"{name}.mp4" or name == "d"
        if name == "b" and target_n == 96:
            raise FakeOOM("CUDA out of memory")
        if name == "c":
            raise ValueError("undecodable")
        if name == "d":
            raise RuntimeError("CUDA error: out of memory")
        return BR.pack_cache(*synthetic_outputs()[:3], 0.4, name=name, interval=1, fps=1.0,
                             total=4, target_n=target_n, forward_s=0.0)

    def run():
        return BR.run_worker(keys, out, videos, 0, 1, 96, lambda: (reconstruct, {"model_revision": "x"}),
                             (FakeOOM,), None)

    assert run() == BR.OOM_EXIT                          # a done, b hit OOM at 96
    assert calls == [("a", 96), ("b", 96)] and (out / "a.npz").exists()
    assert BR.read_marks(out, "reduced") == {"b"}
    assert run() == BR.OOM_EXIT                          # b at 48, c logged, d (RuntimeError OOM)
    assert calls[2:] == [("b", 48), ("c", 96), ("d", 96)]
    mb = BR.read_meta(out / "b.npz")
    assert (mb["target_n"], mb["oom_retry"], mb["video_key"], mb["model_revision"]) == (48, True, "scannet/b", "x")
    assert BR.read_meta(out / "a.npz")["oom_retry"] is False
    log = (out / "failures_shard0.log").read_text()
    assert "scannet/c\tValueError: undecodable" in log and "Traceback" in log
    assert run() == BR.OOM_EXIT                          # d OOMs again at 48 -> hard
    assert calls[-1] == ("d", 48) and BR.read_marks(out, "hard") == {"d"}
    n = len(calls)
    assert run() == 0                                    # only c is retried; d is skipped
    assert calls[n:] == [("c", 96)]
    assert BR.status(keys, out) == 1                     # c and d missing


def test_worker_shards_split_the_list(tmp_path):
    keys = [f"scannet/s{i}" for i in range(7)]
    parts = [BR.shard_of(keys, k, 3) for k in range(3)]
    assert sorted(sum(parts, [])) == sorted(keys) and parts[1] == ["scannet/s1", "scannet/s4"]
    seen = []

    def make():
        return (lambda video, name, tn: seen.append(name) or BR.pack_cache(
            *synthetic_outputs()[:3], 0.4, name=name, interval=1, fps=1.0, total=4, target_n=tn,
            forward_s=0.0)), {}
    assert BR.run_worker(keys, tmp_path, tmp_path, 1, 3, 96, make, (FakeOOM,)) == 0
    assert seen == ["s1", "s4"]
    called = []
    assert BR.run_worker(keys, tmp_path, tmp_path, 1, 3, 96, lambda: called.append(1), (FakeOOM,)) == 0
    assert not called                                    # nothing to do: the model is never loaded


def test_supervisor_restarts_after_oom_exit(tmp_path):
    counter = tmp_path / "n"
    script = (f"import pathlib,sys; p=pathlib.Path({str(counter)!r}); n=int(p.read_text()) if p.exists() else 0;"
              f" p.write_text(str(n+1)); sys.exit({BR.OOM_EXIT} if n < 2 else 0)")
    with open(tmp_path / "log", "w") as log:
        assert BR.supervise([sys.executable, "-c", script], log=log, pause_s=0) == 0
    assert counter.read_text() == "3"
    with open(os.devnull, "w") as log:
        assert BR.supervise([sys.executable, "-c", "import sys; sys.exit(1)"], log=log, pause_s=0,
                            max_crashes=2) == 1
    script = (f"import pathlib,sys; p=pathlib.Path({str(counter)!r}); p.write_text(str(int(p.read_text())+1));"
              f" sys.exit({BR.FATAL_EXIT})")
    with open(os.devnull, "w") as log:
        assert BR.supervise([sys.executable, "-c", script], log=log, pause_s=0) == BR.FATAL_EXIT
    assert counter.read_text() == "4"                   # a setup error is not retried


def test_worker_setup_error_is_fatal(tmp_path, monkeypatch):
    (tmp_path / "m.json").write_text(json.dumps({"videos": ["scannet/x"], "items": []}))

    def no_pi3(*a, **k):
        raise SystemExit("cannot import the official Pi3 code")
    monkeypatch.setattr(BR, "worker_main", no_pi3)
    assert BR.main(["--worker", "--manifest", str(tmp_path / "m.json"), "--out", str(tmp_path / "r"),
                    "--no-bake"]) == BR.FATAL_EXIT


def test_load_keys(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"videos": ["scannet/x", "arkitscenes/1"], "items": []}))
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"items": [dict(_vsi_rows()[0], dataset="mindcube", scene_name="mc_1")]}))
    assert BR.load_keys([str(a), str(b), str(a)]) == ["scannet/x", "arkitscenes/1", "mindcube/mc_1"]
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"videos": ["scannetpp/x"], "items": []}))
    with pytest.raises(SystemExit, match="separate"):
        BR.load_keys([str(a), str(c)])


def test_reconstructor_glue_on_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    import cv2
    video = tmp_path / "scannet" / "v.mp4"
    video.parent.mkdir()
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    if not wr.isOpened():
        pytest.skip("OpenCV cannot write mp4 here")
    for i in range(20):
        wr.write(np.full((48, 64, 3), 10 * i, np.uint8))
    wr.release()

    def load_images(path, interval=1):
        cap, frames, i = cv2.VideoCapture(path), [], 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % interval == 0:
                frames.append(torch.from_numpy(fr[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255)
            i += 1
        return torch.stack(frames)

    pts, conf, poses, _ = synthetic_outputs(n=5, h=48, w=64)

    def model(x):
        assert x.shape == (1, 5, 3, 48, 64)
        logit = torch.logit(torch.from_numpy(conf))
        return {"points": torch.from_numpy(pts)[None], "conf": logit[None, ..., None],
                "camera_poses": torch.from_numpy(poses)[None], "metric": torch.tensor([0.4])}

    reconstruct = BR.make_reconstructor(model, load_images, torch, device="cpu")
    arrays, meta = reconstruct(video, "v", 5)
    assert (meta["src_total_frames"], meta["fps"], meta["interval"], meta["n_frames"]) == (20, 10.0, 4, 5)
    assert np.allclose(arrays["timestamps"], [0, 0.4, 0.8, 1.2, 1.6])
    assert arrays["points"].shape == (5, 24, 32, 3) and meta["full_hw"] == [48, 64]
    assert meta["target_n"] == 5 and meta["metric"] == pytest.approx(0.4)
    with pytest.raises(FileNotFoundError):
        reconstruct(tmp_path / "missing.mp4", "missing", 5)
