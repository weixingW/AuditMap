# AuditMap: Self-Auditing Spatial Video Agents with Persistent Map

AuditMap is a tool-using agent for spatial questions about indoor videos and multi-view images. Its design follows from one observation: the tools can return a plausible measurement for the wrong object when the agent gives them a wrong input. AuditMap adds three components to the agent's harness:

1. **Measurement auditing and re-observation.** Before a 3D position is returned, an auditor checks it. It localizes the named object in the selected frame with a separate call to the same vision-language model, and it checks the reconstruction confidence at the clicked pixel. A failed check withholds the measurement and guides the agent to a better view.
2. **A persistent map.** Frames, geometric views and accepted object records are stored outside the conversation, with their timestamps. They can be retrieved again later, and they can be reused across questions about the same video.
3. **Trace correction.** When a later observation resolves a target that failed earlier, AuditMap replaces the failed tool response and regenerates the subsequent reasoning within the remaining budget.

This repository contains:
- the harness (tools, auditor, persistent map, gateway and prompts);
- the evaluation launcher and scorer;
- data-preparation scripts;
- the supervised fine-tuning pipeline behind [AuditMap-9B](https://huggingface.co/phoeniwwx/AuditMap-9B).

## Layout

| Path | Contents |
|---|---|
| `svh/tools/` | MCP tool server: frame access, cached Pi3X geometry, geometric views |
| `svh/audit/` | The auditor: localization, confidence checks, re-observation, unresolved targets, trace-correction requests |
| `svh/cogmap/` | The persistent map: store, schema, text summary, rendering |
| `svh/gateway/` | OpenAI-compatible gateway between the agent and the model server: map-summary injection, image eviction, trace correction, budgets, forced final answers |
| `svh/harnesses/` | Codex CLI adapter and per-episode setup |
| `svh/prompt.py` | The AuditMap prompt and its prompt notes |
| `svh/bench/` | Manifests and the official VSI-Bench scoring functions |
| `run_auditmap.sh` | The default run: the paper's best AuditMap configuration, end to end |
| `scripts/` | Model serving, evaluation launcher, agent runner, scoring |
| `data_prep/` | Benchmark manifests and videos from the official sources; the Pi3X reconstruction cache |
| `sft/` | Teacher-trace export and the SFT trainer for AuditMap-9B |
| `configs/` | Budgets and runtime settings (`default.yaml`) and run presets (`presets/*.env`) |
| `tests/` | Unit tests (`python -m pytest -q`) |

## Requirements

- **Hardware:** Linux with NVIDIA GPUs. The paper serves one model replica per GPU on 8x H200.
- **Python 3.12.** Tested with vLLM 0.18.0, transformers 5.3.0 and torch 2.10.
- **Node.js 22 or later,** for the Codex CLI agent runtime, pinned to `@openai/codex@0.149.1`.
- **Pi3X** (the `pi3` package and the `yyfz233/Pi3X` checkpoint), for building the 3D reconstruction cache. It is used under its own license, which restricts commercial use.

```bash
pip install -e .                                  # add [data], [sft] or [dev] for the optional parts
npm install --prefix vendor @openai/codex@0.149.1
```

## Data

The preparation scripts download each benchmark from its official Hugging Face repository at a pinned revision, then build the manifests and the video layout. Accept each dataset's terms of use first:

```bash
python data_prep/prepare_vsibench.py --src data/vsi/hf --out data/vsi --download     # VSI-Bench (5,130) and VSI-Bench-Debiased (2,362)
python data_prep/prepare_mindcube.py --src data/mindcube/hf --out data/mindcube --download   # MindCube-Tiny (1,050)
python data_prep/prepare_revsi.py --src data/revsi/hf --out data/revsi --download     # ReVSI-Tiny (1,093)
```

Build the reconstruction cache once per video, with one GPU per worker. The tools query it on CPU at run time:

```bash
python data_prep/build_recon_cache.py --manifest data/vsi/vsi-full5130.json \
    --videos data/vsi/videos --out data/vsi/recon --gpus 0,1,2,3,4,5,6,7
```

`data_prep/README.md` describes the directory layout, the pinned sources and the dataset licenses you must accept. Each benchmark keeps its own `videos/` and `recon/` directories; pass them to `run_auditmap.sh` as `VIDEOS` and `RECON`.

## Running

`run_auditmap.sh` runs the paper's best AuditMap configuration end to end. It uses Qwen3.8-27B on VSI-Bench-Debiased, with one vLLM replica per GPU on 8 GPUs and 8 concurrent episodes per replica. It then scores the run (the paper reports 68.1):

```bash
bash run_auditmap.sh
```

The script runs three steps:
1. It starts the model servers with `scripts/serve_vllm.sh`. These bind to 127.0.0.1, and the script stops them when it exits.
2. It runs every question with `scripts/run_eval.py` and the preset `configs/presets/auditmap.env`.
3. It scores the traces with `scripts/score_run.py`.

Results go to `runs/auditmap-qwen3.8-27b-vsi-debiased2362/`:
- `score.json`;
- one JSON trace per question;
- the per-episode persistent maps;
- the logs.

Rerunning the script with the same output directory skips finished questions.

Settings can be overridden through the environment, for example:

```bash
# AuditMap-9B
MODEL=phoeniwwx/AuditMap-9B MODEL_PRESET=auditmap-9b SERVED=qwen3.5-9b EXTRACTION=shared bash run_auditmap.sh
# MindCube-Tiny (multi-view camera tools, per-setting scores)
RUN_PRESET=configs/presets/auditmap_mindcube.env MANIFEST=data/mindcube/mc_tiny1050.json IDMAP=data/mindcube/mc_idmap.json \
    VIDEOS=data/mindcube/videos RECON=data/mindcube/recon bash run_auditmap.sh
```

The other variables are `NGPU`, `WORKERS`, `BASE_PORT`, `OUT` and `KEEP_SERVING=1`. `configs/presets/` also holds the paper's ablations of AuditMap; pass one as `RUN_PRESET`.

## Results

These are headline numbers from the paper, as raw scores with no calibration. See the paper for the full tables, the other backbones and the external baselines.

| Agent model | VSI-Bench-Debiased | MindCube-Tiny |
|---|---|---|
| Qwen3.8-27B | 68.1 (2,362 questions) | 87.9 (1,050 questions) |
| AuditMap-9B | 62.7 (2,332 questions) | 66.3 (1,050 questions) |

Results vary between runs because decoding is stochastic. On the same questions, two runs of the same configuration typically differ by about one point.

## Notes

- All servers started by these scripts bind to 127.0.0.1. To reach a remote GPU machine, use an SSH tunnel rather than a wider bind.
- **Run the agent in an isolated environment.** The Codex CLI is started with `--dangerously-bypass-approvals-and-sandbox`, because Codex refuses MCP tool calls under its other approval modes. The harness takes three precautions:
  - it disables Codex's shell tools in the generated config;
  - it points the proxy variables at a dead local port, which blocks outbound network access;
  - it records every executed command in the trace and flags any that could reach dataset labels.

  None of these is a sandbox. Run evaluations in a container or VM that holds no credentials or files you would not want the agent to read.
- The gateway talks to any OpenAI-compatible endpoint, such as vLLM or a hosted API: set `SVH_LOCAL_OPENAI_BASE` and, if needed, `SVH_UPSTREAM_API_KEY`.
- The paper's baselines (Direct, Tool Agent, Think3D, AlloSpatial) are not part of this release.

## License

Apache-2.0; see `LICENSE`. Datasets, Pi3X and the Codex CLI are used under their own licenses.

## Citation

A citation will be added after publication.
