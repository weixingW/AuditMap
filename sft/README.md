# Supervised fine-tuning (SFT) of the AuditMap student

These scripts reproduce the released SFT checkpoint ("SFT-v2"): a **Qwen3.5-9B** student trained on the traces of a
**Qwen3.8-27B** teacher running the final AuditMap harness. Every model call of a clean, correct teacher episode becomes
one training row. The context of a row is exactly what the teacher received for that call, as recorded by the gateway,
and its target is that call's reply: the thinking, the visible text and the tool calls.

| File | Purpose |
|---|---|
| `export_traces.py` | Selects episodes and turns every model call in the gateway's request dumps into a row (`train.jsonl`, `val.jsonl`, `manifest.json`). |
| `check_rows.py` | Encodes every training row exactly as the trainer will and drops the rows the processor or the length limits reject (`train_ok.jsonl`, `check_rows.json`). |
| `train_sft.py` | Full-parameter SFT on `train_ok.jsonl` (DeepSpeed ZeRO-2, loss on the reply only, tool-call tokens weighted 3x). |
| `zero2.json` | The DeepSpeed configuration used for SFT-v2. |
| `test_sft_utils.py` | Unit tests on synthetic data (`python3 -m pytest -q`; no GPU, model or vLLM needed). |

The defaults of all three scripts are the SFT-v2 settings, so the commands below need only paths.

## Pipeline

```
teacher episodes  --(gateway, SVH_REQUEST_DUMP_DIR)-->  request dumps + trajectory records
                  --export_traces.py-->  train.jsonl / val.jsonl
                  --check_rows.py-->     train_ok.jsonl
                  --train_sft.py-->      OUT/final
```

### 1. Collect teacher episodes with the request dump enabled

Serve the teacher with vLLM behind the `svh` gateway and run the AuditMap harness on the training questions. Start every
gateway process with `SVH_REQUEST_DUMP_DIR` set; without it the gateway records nothing, and these episodes cannot be
exported. Use one dump directory per gateway process, named `reqdump_<tag>` inside the run directory:

```bash
export SVH_REQUEST_DUMP_DIR=/abs/path/RUN/reqdump_a     # in the environment of the gateway process
```

For every model call the gateway appends one JSON line to `<dump-dir>/<session>.jsonl`
(`svh.gateway.app._dump_request`):

- `session`, `call` (index in this file), `t` (Unix time), and `status` (the upstream HTTP status).
- `request`: the Anthropic Messages payload exactly as the model received it. That is after map-text injection, image
  eviction, the image cap and any forced-answer rewrite. Images are replaced by `{"type": "sha256", ...}` references.
- `response`: `content` (including `thinking` blocks), `stop_reason` and `usage`.

Images are written once, by content hash, to `<dump-dir>/img/<sha[:2]>/<sha>.<ext>`;
`svh.gateway.app.load_request_dump` reads a session back with the images re-inlined.

The dump is the only faithful record of the teacher's context. The harness's own transcript lacks the injected map text,
the evictions and the forced answers, so rows must not be built from it.

The exporter also reads the trajectory records the harness writes, `*__q<id>.json` (`svh.trajectory.Trajectory`).
It uses their `question_id`, `question_type`, `score` (from `svh.bench.score`, which is MRA for numeric types),
`tags`, `error`, `final_answer`, `started_at`, `finished_at`, `usage.session_id` and `usage.exhausted_reason`.
By default it expects the run-directory layout

```
RUN/shard0/r0/*__q<id>.json     trajectory records   (or pass --episodes DIR)
RUN/reqdump_*/                  request dumps        (or pass --dumps DIR [DIR ...])
```

Several collectors can share one run directory. A question that is re-run appends to the same session file, and only
calls inside the scored attempt's `[started_at, finished_at]` window (with 5 s of slack) are used.

### 2. Export rows

```bash
python export_traces.py --run-dir RUN --out DATA
```

**Episode selection:**

- Multiple-choice episodes must score 1.0; numeric episodes must reach MRA >= 0.5 (`--min-num`).
- Excluded: episodes with a run error (infrastructure failure), a `FORMAT_FAILURE` tag, budget exhaustion recorded
  by the gateway (`usage.exhausted_reason`), or an empty final answer.

**Call selection:** a call becomes a row only if all of these hold:

- it returned status 200;
- it did not stop on `max_tokens`;
- its reply contains a tool call or non-empty text (a reply of thinking alone would teach the model to stop
  empty-handed).

All calls of a kept episode are used (`--max-calls 0`). Rows whose images are missing from the store are counted
(`rows_missing_image`) and skipped. Whole episodes go to `val.jsonl` by a hash of the question id (`--val-frac 0.03`).
The trainer does not read `val.jsonl`; it is held out for loss checks.

**Conversion.** The request is converted to OpenAI chat messages by vLLM's own Anthropic-to-OpenAI conversion
(`AnthropicServingMessages._convert_anthropic_to_openai_request`). This is exactly what the served model receives.
This step needs **vLLM 0.18.0** importable. The function is internal to vLLM, and another version may move it or
convert differently, which would change the training context.

Messages are then flattened the way vLLM renders them for Qwen chat templates (content format `"string"`): per message,
its image placeholders first, then its non-empty text parts, joined by `"\n"`.

**Row format.** One JSON object per line:

- `messages`: OpenAI-style, with `tool_calls` and `role: tool`. History turns carry no thinking, because the harness
  does not send it back.
- The final assistant turn is the target: `"<think>\n{thinking}\n</think>\n\n{text}"` plus its `tool_calls`.
- `tools`: a JSON string.
- `images`: absolute paths into the dump's image store, one per `<image>` placeholder, in order.
- `qid`, `qtype`, `call` and `input_tokens`.

### 3. Check rows

```bash
python check_rows.py --data DATA --model STUDENT
python -c "import json,sys; r=json.load(open('DATA/check_rows.json')); sys.exit(0 if r['errors']==0 and r['ok']>0 else 1)"
```

Every row of `train.jsonl` is encoded with the student's processor through the trainer's own `encode_row`. Rows are
dropped, never truncated, for these reasons:

| Reason | Cause |
|---|---|
| `too_long` | more than 49,152 tokens in total, images included |
| `target_too_long` | a reply of more than 12,288 tokens |
| `no_thinking` | a reply without reasoning |
| `prompt_not_prefix`, `boundary_merge` | the reply cannot be separated from its context token-exactly |

A row that raises is counted as `error:<ExceptionType>` instead of ending the pass; a missing image, for example, is
`error:FileNotFoundError`. Train only when `errors` is 0. `train_ok.jsonl` keeps the input order. `--workers` sets the
number of encoding processes, each with two threads; the output does not depend on it.

### 4. Train

```bash
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
python -m torch.distributed.run --nproc_per_node 8 train_sft.py --data DATA --model STUDENT --out DATA/ckpt
```

The final model and processor are written to `DATA/ckpt/final`. Intermediate checkpoints, every 50 updates with the
last two kept, hold weights only (`save_only_model`), so they cannot resume a run.

Rows per update = GPUs x 1 row per GPU x `--grad-accum`. The defaults assume 8 GPUs (64 rows per update). On other
GPU counts, scale `--grad-accum` to keep 64.

## SFT-v2: exact command lines

These are the commands of the released run with every flag written out. All of them are the defaults. `STUDENT` is
the base Qwen3.5-9B checkpoint directory, and `--deepspeed` defaults to the `zero2.json` next to `train_sft.py`:

```bash
python export_traces.py --run-dir RUN --out DATA --max-calls 0 --min-num 0.5 --val-frac 0.03
python check_rows.py --data DATA --model STUDENT --max-len 49152 --max-target 12288 --workers 48
python -c "import json,sys; r=json.load(open('DATA/check_rows.json')); sys.exit(0 if r['errors']==0 and r['ok']>0 else 1)"
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
python -m torch.distributed.run --nproc_per_node 8 train_sft.py --data DATA --model STUDENT --out DATA/ckpt \
    --lr 1e-5 --epochs 1 --grad-accum 8 --tool-weight 3 --warmup 0.03 --max-len 49152 --max-target 12288 \
    --attn sdpa --save-steps 50 --seed 20261026
```

### Hyperparameters

| Setting | Value |
|---|---|
| Student / teacher | Qwen3.5-9B / Qwen3.8-27B running the final AuditMap harness |
| Trained parameters | all, except the vision tower (parameters whose names contain `visual`) |
| Loss | cross-entropy on reply tokens only (thinking, text, tool calls, closing `<|im_end|>`) |
| Tool-call weighting | tokens starting inside `<tool_call>...</tool_call>` count 3x; each reply's loss is its weighted mean |
| Logits | only for the reply (`logits_to_keep = reply length + 1`) |
| Epochs | 1 |
| Learning rate | 1e-5, cosine schedule, 3% linear warmup |
| Optimizer | Trainer default AdamW (`adamw_torch_fused` with torch >= 2.8; betas 0.9/0.999, eps 1e-8), weight decay 0, gradient clipping 1.0 |
| Batch | 1 row per GPU, gradient accumulation 8, 8 GPUs = 64 rows per update |
| Precision | bf16 |
| Memory | DeepSpeed ZeRO-2 (`zero2.json`); gradient checkpointing (non-reentrant) |
| Attention | `sdpa` |
| Length limits | 49,152 tokens per row, 12,288 reply tokens; longer rows are dropped |
| Data order | the Trainer's shuffled sampler, seed 20261026 |

### Expected numbers (SFT-v2 corpus)

| Stage | Count |
|---|---|
| Selected teacher episodes | 1,738 |
| Exported rows (every usable model call) | 33,383: 32,347 train rows from 1,684 episodes; 1,036 val rows from 54 held-out episodes |
| Rows kept by `check_rows.py` | 31,329 (dropped: 829 too long, 185 reply too long, 4 boundary merges; 0 errors) |
| Tokens in kept rows | 690M; median 19,494 per row (p95 39,557); median reply 1,363 (p95 7,020) |
| Updates | 490 (1 epoch at 64 rows per update) |
| Wall time | 7.3 h on 8 x H200 (about 54 s per update) |
| Mean training loss | 0.57 |

## Environment

The released run used **transformers 5.3.0**, **torch 2.10.0** (CUDA 12.9), **DeepSpeed 0.19.6**, **accelerate
1.13.0**, tensorboard and Pillow. flash-linear-attention 0.4.2 and causal-conv1d 1.6.1 were also installed; transformers
uses them, when present, for the linear-attention layers of Qwen3.5. The export step ran with **vLLM 0.18.0**.

Pin the training stack to these versions to reproduce the checkpoint. Later transformers releases removed
`TrainingArguments.warmup_ratio`, which `train_sft.py` passes; there, the warmup ratio is given as a float
`warmup_steps` instead.

## Design notes

- **Own trainer.** The context, as vLLM builds it from the gateway's request, contains consecutive user turns:
  tool-result images and the injected map text each become a user message. A generic SFT template that refuses or merges
  them, or that supervises the whole sequence, would train on something other than what the served model sees and
  writes. Each row is therefore rendered with the student's own chat template:

  ```
  prompt = apply_chat_template(context, tools, add_generation_prompt=True)
  target = apply_chat_template(context + [reply], tools)[len(prompt):]   # up to and including <|im_end|>
  ```

  A row is kept only if the reply tokens are exactly the tail of the encoded sequence.
- **Reply-only logits.** Logits are computed only for the reply (`logits_to_keep`). A 30k-token context would
  otherwise materialise a 30k x vocabulary logit tensor and run out of memory in the cross-entropy.
- **ZeRO-2, not ZeRO-3.** Under ZeRO-3 every rank must run the same modules in the same order. A rank whose row has no
  image skips the vision tower while the others all-gather its weights, and training hangs. The 9B model fits under
  ZeRO-2.
- **SDPA, not FlashAttention-2.** transformers' FlashAttention-2 path crashed with an illegal memory access in the
  full-attention layers on the first step (with Qwen's 3-D mRoPE position ids).
- **`model_accepts_loss_kwargs = False`.** The model's `forward` takes `**kwargs`, so with a custom `compute_loss` the
  Trainer would otherwise assume the loss is already normalised over the accumulation window. It would then skip the
  division by the gradient-accumulation steps and take an 8x larger step than configured.
- **No rejection inside a step.** Rows the encoder rejects are removed by `check_rows.py` beforehand, so a training
  step never skips a row; the dataset raises if it meets one.

## Checks run on the original pipeline

These checks were run on a 300-episode trial export (2,379 rows) before the released run:

- The calls found in the dumps matched the gateway's per-episode model-call count (300/300).
- Every referenced image existed.
- The trainer's prompt tokens were identical to the served student's vLLM `/tokenize` output for the same context,
  images included (60/60 rows).
- The loss covered only the reply (60/60).
- The supervised tool calls parsed back with vLLM's tool parser (60/60).
- The per-token NLL from the training forward matched vLLM's prompt log-probabilities to within 0.001-0.006.
- Replacing the images with grey images raised the NLL (6/6).
- The saved checkpoint's chat template, tokenizer and image processor were identical to the base model's.

These are worth repeating if any library version changes.
