# Data preparation

These scripts build the four evaluation sets (VSI-Bench, VSI-Bench-Debiased, ReVSI-Tiny and
MindCube-Tiny) in the format the harness reads, lay out their videos, and precompute the Pi3X
reconstructions behind the geometry tools. Every source is a public Hugging Face repository pinned
to a revision. Each script checks its inputs against pinned sha256 values and prints whether its
output items match the manifests the paper's numbers were computed on.

| script | builds |
|---|---|
| `prepare_vsibench.py` | `vsi-full5130.json`, `vsi-debiased2362.json`, `videos/{arkitscenes,scannet,scannetpp}/` (`--ablation-subset` adds `deb_s1000.json`) |
| `prepare_revsi.py` | `revsi-tiny1092.json`, `revsi_types.json`, `videos/{3rscan,arkitscenes,multiscan,scannet,scannetpp}/` (`--full` adds `revsi-full6808.json`) |
| `prepare_mindcube.py` | `mc_tiny1050.json`, `mc_idmap.json`, `videos/mindcube/` (lossless, 1 frame per second) |
| `build_recon_cache.py` | `recon/<scene_name>.npz`, one per video, with the room alignment baked in |
| `test_data_prep.py` | offline tests (`python3 -m pytest -q data_prep`) |

Requirements: Python 3.10+, `numpy`, `opencv-python`, `Pillow`, `pyarrow` (Debiased ids and
ReVSI), `huggingface_hub` (for `--download`), and `ffmpeg` with the `libx264rgb` encoder for
MindCube (a static ffmpeg build or `pip install imageio-ffmpeg` both work). The reconstruction
step needs a CUDA GPU, PyTorch and the official Pi3 code (see below).

## Licenses you must accept first

The code in this repository is Apache-2.0. That license does not cover any of the data or the
Pi3X weights. Read and accept each of these before you download anything:

| what | terms | needed for |
|---|---|---|
| VSI-Bench annotations ([`nyu-visionx/VSI-Bench`](https://huggingface.co/datasets/nyu-visionx/VSI-Bench)) | Apache-2.0 | VSI-Bench, Debiased |
| ReVSI annotations ([`3dlg-hcvc/ReVSI`](https://huggingface.co/datasets/3dlg-hcvc/ReVSI)) | Apache-2.0 | ReVSI |
| MindCube ([`MLL-Lab/MindCube`](https://huggingface.co/datasets/MLL-Lab/MindCube)) | MIT (dataset card) | MindCube |
| ScanNet ([terms of use](https://github.com/ScanNet/ScanNet)) | ScanNet Terms of Use | VSI-Bench and ReVSI videos |
| ScanNet++ ([terms of use](https://kaldir.vc.in.tum.de/scannetpp/)) | ScanNet++ Terms of Use | VSI-Bench and ReVSI videos |
| ARKitScenes ([license](https://github.com/apple/ARKitScenes)) | ARKitScenes license | VSI-Bench and ReVSI videos |
| 3RScan ([terms of use](https://github.com/WaldJohannaU/3RScan)) | 3RScan Terms of Use | ReVSI videos |
| MultiScan ([project page](https://3dlg-hcvc.github.io/multiscan/)) | MultiScan terms | ReVSI videos |
| Pi3X weights ([`yyfz233/Pi3X`](https://huggingface.co/yyfz233/Pi3X)) | CC BY-NC 4.0, non-commercial | reconstructions |
| Pi3 code ([`yyfz/Pi3`](https://github.com/yyfz/Pi3)) | BSD 3-Clause | reconstructions |

The VSI-Bench and ReVSI videos are re-encoded captures from the scene datasets above, so those
datasets' terms apply to the videos. Several of them limit use to non-commercial research. The
reconstruction caches are outputs of the non-commercial Pi3X weights; treat them as research-only
and do not redistribute them. Nothing here is vendored. Each script downloads from the official
repositories, and only when you pass `--download`.

## Layout

Each benchmark has its own data root. VSI-Bench and ReVSI share scene names but not videos:
189 ReVSI-Tiny videos have the same `<dataset>/<scene>` key as a VSI-Bench video. ReVSI re-processed
its captures to a fixed resolution and frame rate, and rotated the ARKitScenes ones sky-up. So the
videos and caches must not share a directory.

```
data/
  vsi/
    hf/                         downloaded: test.jsonl, pruned_ids.txt, test_debiased.parquet, *.zip
    vsi-full5130.json
    vsi-debiased2362.json
    deb_s1000.json              optional: the ablation subset
    videos/<dataset>/<scene_name>.mp4
    recon/<scene_name>.npz
  revsi/
    hf/                         downloaded: all_frame/test-00000-of-00001.parquet,
                                metadata/tiny_set_question_ids.txt, video.zip
    revsi-tiny1092.json
    revsi_types.json
    videos/<dataset>/<scene_name>.mp4
    recon/<scene_name>.npz
  mindcube/
    hf/data.zip                 downloaded
    mc_tiny1050.json
    mc_idmap.json
    videos/mindcube/<video>.mp4
    recon/<video>.npz
```

### What the harness reads

- **Manifest** (`scripts/run_harness.py --manifest`, read by `svh.bench.vsi.load_manifest`): only
  `items` is read. Each item has exactly the seven `Item` fields `id, dataset, scene_name,
  question_type, question, ground_truth, options`. An extra key makes `Item(**item)` fail, so the
  MindCube setting lives in `mc_idmap.json` and ReVSI's own question types in `revsi_types.json`.
  The other top-level keys (`name`, `source_file`, `source_sha256`, `videos`, `stats`, `subset_of`,
  `source`) are provenance only.
- **Videos** (`scripts/run_harness.py --videos`, default `data/vsi/videos`): passed to the tool
  server as `SVH_VIDEO_ROOT`. `svh/tools/frames.py` (`FrameStore.path_for`) opens
  `<video_root>/<dataset>/<scene_name>.mp4`.
- **Reconstructions**: the root is `geometry.recon_root` in the config (default `data/vsi/recon`).
  A relative path is resolved against the repository root. `svh/harnesses/base.py`
  (`_recon_for`) looks up `<recon_root>/<scene_name>.npz`. The cache is flat: the file name is
  the last component of the video key. A matching file is passed to the tool server as
  `SVH_RECON` (`svh/tools/mcp_server.py`, `--recon`) and to the cognitive map. The server
  registers the geometry tools only when that file exists, and loads it with `Recon.load`
  (`svh/tools/geometry_e.py`) on the first geometry call. A video without a cache file
  therefore runs with the frame tools only, and the run does not fail.
  `scripts/run_harness.py --no-geometry` blanks the root.
- To evaluate ReVSI or MindCube, point `--manifest` and `--videos` at that benchmark's files and
  `--recon-root` at its `recon/` directory (`scripts/run_eval.py` writes the config override).

## Commands

Run from the repository root. Paths are arguments, and the defaults are the layout above.

```bash
# VSI-Bench and VSI-Bench-Debiased (5.7 GB of video zips; only the 288 test videos are extracted)
python data_prep/prepare_vsibench.py --src data/vsi/hf --out data/vsi --download [--ablation-subset]

# ReVSI-Tiny (video.zip is 4.9 GB; 308 videos are extracted)
python data_prep/prepare_revsi.py --src data/revsi/hf --out data/revsi --download

# MindCube-Tiny (data.zip is 644 MB; 408 videos are encoded)
python data_prep/prepare_mindcube.py --src data/mindcube/hf --out data/mindcube --download

# Pi3X caches, one worker per GPU; rerun the same command to resume
python data_prep/build_recon_cache.py --manifest data/vsi/vsi-full5130.json \
    --videos data/vsi/videos --out data/vsi/recon --gpus 0,1,2,3,4,5,6,7
python data_prep/build_recon_cache.py --manifest data/revsi/revsi-tiny1092.json \
    --videos data/revsi/videos --out data/revsi/recon --gpus 0,1,2,3
python data_prep/build_recon_cache.py --manifest data/mindcube/mc_tiny1050.json \
    --videos data/mindcube/videos --out data/mindcube/recon --gpus 0,1
python data_prep/build_recon_cache.py --manifest data/vsi/vsi-full5130.json \
    --videos data/vsi/videos --out data/vsi/recon --status
```

Useful options:

- `--no-videos` writes the manifests only. Without `--download`, the scripts expect the files to
  be in `--src` already.
- `prepare_vsibench.py --videos-from DIR [--link]` uses videos you have already extracted
  (`DIR/<dataset>/<scene>.mp4`), and `prepare_revsi.py --videos-src` accepts `video.zip` or a
  directory with `all_frame/`.
- `--verify-zips` / `--verify-zip` hash the archives against the pinned sha256.
- Every layout step skips files that are already in place, so an interrupted run can be rerun.

### Reconstruction cache

`build_recon_cache.py` generalizes the batch script used for the paper. Each cache stores:

| key | contents |
|---|---|
| `points` | `(N, H/2, W/2, 3)` float16, world points in metres |
| `conf` | `(N, H/2, W/2)` uint8, the confidence probability × 255 |
| `poses` | `(N, 4, 4)` float32, camera-to-world in the OpenCV convention |
| `up`, `e1`, `e2` | float32 unit vectors: up is gravity-up, e1/e2 span the floor plane |
| `timestamps` | `(N,)` float32, seconds into the source video |
| `meta` | JSON with `video`, `n_frames`, `interval`, `fps`, `src_total_frames`, `full_hw`, `store_hw`, `target_n`, `metric`, `floor`, `ceiling`, `cam_height`, `footprint_*`, `area_rect` and `forward_s`, plus `align_deg`, `oom_retry`, `video_key` and the model revision |

- **Keyframes.** About 96 per video: every `max(1, round(frames / 96))`-th frame. Pi3's own
  `load_images_as_tensor` decodes and resizes them, so a 640×480 video is processed at 574×434.
  Each video gets one forward pass in bfloat16.
- **Up direction and floor.** Gravity-up is the negated mean camera y axis. The floor and the
  ceiling are the 2nd and 98th height percentiles of the points with confidence > 0.5.
- **Room alignment.** `Recon.align_to_room` rotates `e1/e2` onto the walls. The script computes
  this on the stored arrays and writes it to the file (`meta.align_deg`), so the tool server
  skips the sweep at start-up. A slow start-up can make a harness give up on the tool server.
  `--bake-only` adds the alignment to existing caches.
- **Batches.** `--shard K --shards N` runs one worker on one GPU, and `--gpus` starts one worker
  per listed GPU. Finished videos are skipped. A file appears only once it is complete. Each
  failing video is logged with its traceback in `failures_shard<K>.log`.
- **Out of memory.** The worker exits with code 75 and the supervisor restarts it, because an
  in-process retry fails on a fragmented allocator. The video is then retried at 48 keyframes
  and recorded as `target_n: 48, oom_retry: true`. A second OOM lists it in `hard.txt`.
- **Pi3X.** Install the official Pi3 code yourself (clone `yyfz/Pi3` and install its
  requirements), and pass `--pi3-src` if `pi3` is not importable. The weights load from
  `yyfz233/Pi3X` at revision `bb1deea4d7423de5b30691739cb451a3f57dc1d5` (`--model` also accepts a
  local directory). Every revision of that repository that has weights holds the same
  `model.safetensors`. The commit of your Pi3 checkout is recorded in each cache's meta when it
  can be determined.
- **Determinism.** GPU inference is not bitwise deterministic, so a rebuilt cache can differ
  slightly from ours. Some videos may yield no confident points, which is reported as a failure.
  In our MindCube run this happened for 4 of 534 view sets. The questions on such a video run
  with the frame tools only.

## Sources

| benchmark | repository @ revision | files |
|---|---|---|
| VSI-Bench | `nyu-visionx/VSI-Bench` @ `3a6a1cf9ac54c403509b15260897cc6ddc41b408` | `test.jsonl` (sha256 `aa3ff8cc…db9db`), `pruned_ids.txt`, `test_debiased.parquet`, `arkitscenes.zip`, `scannet.zip`, `scannetpp.zip` |
| VSI-Bench-Debiased | same | the 2,362 rows of `test_debiased.parquet`, which is what lmms-eval's `vsibench_debiased` task loads. This is equal to `test.jsonl` minus `pruned_ids.txt`, and both are checked when present. |
| ReVSI | `3dlg-hcvc/ReVSI` @ `345a811321e2c9ec2b91a2e8df13e3a124584fa8` | `all_frame/test-00000-of-00001.parquet`, `metadata/tiny_set_question_ids.txt`, `video.zip` (`all_frame/<scene_id>.mp4`) |
| MindCube | `MLL-Lab/MindCube` @ `9c941b46a6bd65b6914669ef7a579948fc9c8467` | `data.zip`: `data/raw/MindCube_tinybench.jsonl` and the images under `data/other_all_image/` |
| Pi3X | `yyfz233/Pi3X` @ `bb1deea4d7423de5b30691739cb451a3f57dc1d5` | `config.json`, `model.safetensors` |

Conversion details:

- **VSI-Bench.** Items are copied field by field from `test.jsonl`, in file order.
  `scene_name` and `ground_truth` are stored as strings. `videos` is the sorted set of
  `<dataset>/<scene_name>` keys. The Debiased manifest keeps the full manifest's item order.
- **Ablation subset** (`deb_s1000.json`, 989 questions). This is drawn from the Debiased manifest
  with seed 0. It has 125 questions per type, except route planning, where it takes all 114, and
  relative direction, which is split 42/42/41 over easy/medium/hard. Each type's sample is split
  into two alternating halves, and the types are interleaved within each half.
- **ReVSI.**
  - Ground truth comes from the all-frame subset.
  - Dataset names become `arkitscenes, scannet, scannetpp, multiscan, 3rscan`.
  - ReVSI's 13 question types are mapped onto the VSI-Bench types: closest/farthest become
    `object_rel_distance`, forward/backward become `object_rel_direction_easy|hard`, and
    single/multiple become `object_counting` and `room_size_estimation`. The original types are
    kept in `revsi_types.json`.
  - The name `revsi-tiny1092` is historical. The file holds all 1,093 ids listed in
    `tiny_set_question_ids.txt`.
- **MindCube.**
  - Item `k` (0-based row of `MindCube_tinybench.jsonl`) has id `31000000 + k`.
  - The inline options (`… A. TV B. Sofa …`) are split into `options`, as for VSI-Bench
    multiple-choice items. `ground_truth` is the answer letter.
  - The 2–4 views of a question become one lossless video: libx264rgb, qp 0, one frame per
    second, image k at k−1 seconds. The video is named `mc_` plus the first 12 hex digits of
    `sha1("|".join(image paths))`, so questions on the same views share it. Every video is
    decoded again and must match its source images pixel for pixel.
  - `mc_idmap.json` maps each item id to the official MindCube id, its setting
    (`rotation` / `among` / `around`, for the per-setting scores), the video name, and the number
    of views.

## What was checked

These checks used the pinned public files:

| output | result |
|---|---|
| `vsi-full5130.json` | byte-identical to the manifest used for the paper, rebuilt from `test.jsonl` |
| `vsi-debiased2362.json` | identical in every byte except `subset_of`. The paper's copy recorded an absolute path of the original machine there; the script writes the relative label `data/vsi/vsi-full5130.json`, and `--subset-of-label` reproduces any other value. The id list is the same whether it comes from `test_debiased.parquet` or from `test.jsonl` minus `pruned_ids.txt`. |
| `revsi-tiny1092.json`, `revsi_types.json` | byte-identical, rebuilt from the all-frame parquet and the Tiny id list |
| `deb_s1000.json` | identical in every byte except `source`, which in the paper's copy also held an absolute path. The script writes `data/vsi/vsi-debiased2362.json`; use `--ablation-source-label` to change it. |
| `mc_tiny1050.json` | byte-identical, rebuilt from `MindCube_tinybench.jsonl` |
| `mc_idmap.json` | identical to the paper's id map for all 1,050 Tiny ids. The paper's file also listed 150 ids (32000000 and up) of a development set drawn from MindCube's training split to adapt the harness. Evaluation does not use it, and it is not rebuilt here. |
| VSI-Bench video zips | sha256 equal to the pinned values. All 288 test videos are present under the expected member names. |

These were not checked against our files:

- **ReVSI videos.** `video.zip` was not downloaded for this check. Its member list
  (`all_frame/<scene_id>.mp4` for all 380 scenes of the all-frame subset) was read from the
  archive's central directory.
- **MindCube videos.** These were not rebuilt, because the images were not downloaded. The
  encoder pipeline was tested on synthetic images: the decoded frames are identical to the
  source, at 1 fps with the expected frame count. ffmpeg/x264 versions can change the mp4
  bytes but not the decoded pixels, and the script verifies the pixels.
- **Reconstruction caches.** These need a GPU and Pi3X. The tests cover the steps around the
  forward pass on synthetic geometry and on CPU:
  - turning model outputs into cache arrays;
  - baking the alignment, which matches `Recon.load`'s start-up sweep bit for bit and recovers
    the wall direction;
  - loading the result with the released `Recon`;
  - sharding, resuming, failure logging, the OOM retry and the supervisor restart.

  The forward pass itself and the Pi3 image loader are not exercised.

## Tests

```bash
python3 -m pytest -q data_prep
```

The synthetic tests always run. Tests on the official files run when those files are found:
in the `hf/` directories of the layout above (relative to the current directory or the
repository root), or in:

- `VSIBENCH_SRC`: the directory with `test.jsonl` and friends;
- `MINDCUBE_SRC`: `data.zip`, or the extracted archive;
- `REVSI_SRC`: the directory with `all_frame/` and `metadata/`.

These tests compare the outputs with the paper's manifests through embedded digests. Set
`REF_MANIFESTS` to a directory of released manifests to also compare file by file, and `FFMPEG`
to choose the ffmpeg binary. The cache tests import the repository's `svh` package, so run them
from the repository root.
