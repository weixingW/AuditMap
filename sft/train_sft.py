#!/usr/bin/env python3
"""Reply-only full-parameter SFT of the student on check_rows.py output.

Rows are rendered with the student's chat template and only the reply is supervised, with tool-call tokens weighted
--tool-weight times; logits are kept for the reply only. A generic SFT framework would refuse or merge the context's
consecutive user turns. ZeRO-2, not ZeRO-3: a rank whose row has no image skips the frozen vision tower, which hangs
ZeRO-3's all-gather.

    python -m torch.distributed.run --nproc_per_node 8 train_sft.py --data DATA --model STUDENT --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
import sys

VISION = "<|vision_start|><|image_pad|><|vision_end|>"


def hf_messages(row: dict) -> tuple[list[dict], dict, list[dict]]:
    """(context, reply, tools) as the chat template expects them."""
    def calls(m):
        return [{**t, "function": {**t["function"], "arguments": json.loads(t["function"]["arguments"])}}
                for t in m.get("tool_calls") or []]
    ctx = []
    for m in row["messages"][:-1]:
        x = {**m, "content": m["content"].replace("<image>", VISION)}
        if m.get("tool_calls"):
            x["tool_calls"] = calls(m)
        ctx.append(x)
    last = row["messages"][-1]
    c = last["content"]
    if c.startswith("<think>\n") and "\n</think>\n\n" in c:
        think, body = c[len("<think>\n"):].split("\n</think>\n\n", 1)
    else:
        think, body = "", c
    tgt = {"role": "assistant", "content": body, "reasoning_content": think}
    if last.get("tool_calls"):
        tgt["tool_calls"] = calls(last)
    return ctx, tgt, json.loads(row["tools"])


def target_text(prompt: str, full: str) -> str | None:
    """The supervised text: everything the full rendering adds after the prompt, up to and including <|im_end|>."""
    if not full.startswith(prompt):
        return None
    t = full[len(prompt):]
    return t[: t.rindex("<|im_end|>") + len("<|im_end|>")] if "<|im_end|>" in t else None


def tool_mask(t: str, offsets) -> list[int]:
    """1 for target tokens that start inside a <tool_call>...</tool_call> span, else 0."""
    import re
    spans = [(m.start(), m.end()) for m in re.finditer(r"<tool_call>.*?</tool_call>", t, re.S)]
    return [int(any(x <= a < y for x, y in spans)) for a, _ in offsets]


def weighted_mean(nll, mask, w: float):
    """Per-reply loss: tool-call tokens count w times (w = 1 gives the plain per-token mean)."""
    wt = 1.0 + (w - 1.0) * mask.to(nll.dtype)
    return (nll * wt).sum() / wt.sum()


def reply_nll(logits, input_ids, n_target: int):
    """Per-token NLL of the reply, from the logits of the last n_target + 1 positions (logits_to_keep)."""
    import torch.nn.functional as F
    lg = logits[:, :-1, :].float()
    labels = input_ids[:, -n_target:]
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), labels.reshape(-1), reduction="none")


def encode_row(row: dict, processor, max_len: int, max_target: int):
    """Model inputs plus `n_target` and `tool_mask`, or (None, reason)."""
    from PIL import Image
    ctx, tgt, tools = hf_messages(row)
    if not tgt["reasoning_content"].strip():
        return None, "no_thinking"
    tok = processor.tokenizer
    prompt = tok.apply_chat_template(ctx, tools=tools, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(ctx + [tgt], tools=tools, tokenize=False)
    t = target_text(prompt, full)
    if t is None:
        return None, "prompt_not_prefix"
    imgs = [Image.open(p).convert("RGB") for p in row["images"]]
    enc = processor(text=[prompt + t], images=imgs or None, return_tensors="pt")
    n_target = len(tok(t, add_special_tokens=False)["input_ids"])
    ids = enc["input_ids"][0]
    if ids.shape[0] > max_len:
        return None, "too_long"
    if n_target > max_target:
        return None, "target_too_long"
    # the target tokens must be exactly the tail of the sequence (no token merged across the boundary)
    if tok.decode(ids[-n_target:]) != t:
        return None, "boundary_merge"
    enc = {k: v for k, v in enc.items()}
    enc["n_target"] = n_target
    import torch
    offs = tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    enc["tool_mask"] = torch.tensor(tool_mask(t, offs), dtype=torch.long)
    return enc, "ok"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Reply-only full-parameter SFT on check_rows.py output.")
    ap.add_argument("--data", required=True, help="export directory holding train_ok.jsonl")
    ap.add_argument("--model", required=True, help="student model directory")
    ap.add_argument("--out", required=True, help="output directory; the final model is written to OUT/final")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    # rows per update = GPUs x grad-accum (64 on 8 GPUs)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=49152)
    ap.add_argument("--max-target", type=int, default=12288)
    ap.add_argument("--warmup", type=float, default=0.03, help="warmup ratio of the cosine schedule")
    ap.add_argument("--deepspeed", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "zero2.json"))
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-steps", type=int, default=50)
    # not flash_attention_2: transformers' FA2 path hits an illegal memory access with Qwen's 3-D mRoPE position ids
    ap.add_argument("--attn", default="sdpa")
    # weight of tool-call tokens in each reply's loss (1.0 = plain mean)
    ap.add_argument("--tool-weight", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=20261026)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)

    import torch
    from torch.utils.data import Dataset
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

    processor = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)

    class Rows(Dataset):
        def __init__(self, path):
            self.rows = [json.loads(l) for l in open(path)]

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            enc, why = encode_row(self.rows[i], processor, a.max_len, a.max_target)
            if enc is None:
                raise ValueError(f"row {i} rejected ({why}); train only on check_rows.py output")
            return enc

    def collate(batch):
        assert len(batch) == 1
        return batch[0]

    class T(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            n = int(inputs.pop("n_target"))
            mask = inputs.pop("tool_mask")
            ids = inputs["input_ids"]
            out = model(**inputs, logits_to_keep=n + 1, use_cache=False)
            nll = reply_nll(out.logits, ids, n)
            return weighted_mean(nll, mask.to(nll.device), a.tool_weight)

    model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                        attn_implementation=a.attn)
    frozen = 0
    for name, p in model.named_parameters():
        if "visual" in name:
            p.requires_grad_(False)
            frozen += p.numel()
    print(f"frozen vision params: {frozen / 1e6:.0f}M", flush=True)

    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps, warmup_ratio=a.warmup,
        lr_scheduler_type="cosine", weight_decay=0.0, bf16=True, logging_steps=5, save_strategy="steps",
        save_steps=a.save_steps, save_total_limit=2, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, deepspeed=a.deepspeed, report_to=["tensorboard"],
        dataloader_num_workers=4, remove_unused_columns=False, seed=a.seed, save_only_model=True)
    tr = T(model=model, args=args, train_dataset=Rows(os.path.join(a.data, "train_ok.jsonl")), data_collator=collate)
    # The forward takes **kwargs, so Trainer would assume the loss is already normalised over the accumulation window
    # and skip dividing it by grad_accum.
    tr.model_accepts_loss_kwargs = False
    tr.train()
    tr.save_model(os.path.join(a.out, "final"))
    processor.save_pretrained(os.path.join(a.out, "final"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
