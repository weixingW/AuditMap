#!/usr/bin/env python3
"""Keep the exported rows that train_sft.encode_row accepts: DATA/train.jsonl -> DATA/train_ok.jsonl, same order.

Rejection reasons and length statistics go to DATA/check_rows.json. A row that raises is counted as
`error:<ExceptionType>`; `errors` must be 0 before training.

    python check_rows.py --data DATA --model STUDENT
"""
import argparse, collections, json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_proc = None
_args = None


def _init(model, max_len, max_target):
    global _proc, _args
    # by default each worker's torch takes every core
    import torch
    torch.set_num_threads(2)
    from transformers import AutoProcessor
    _proc = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    _args = (max_len, max_target)


def _one(line):
    from train_sft import encode_row
    try:
        enc, r = encode_row(json.loads(line), _proc, *_args)
    except Exception as e:                                        # noqa: BLE001
        return line, f"error:{type(e).__name__}", 0, 0
    if enc is None:
        return line, r, 0, 0
    return line, r, int(enc["input_ids"].shape[1]), int(enc["n_target"])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Drop the exported rows the trainer would reject.")
    ap.add_argument("--data", required=True, help="export directory holding train.jsonl")
    ap.add_argument("--model", required=True, help="student model directory (its processor encodes the rows)")
    ap.add_argument("--max-len", type=int, default=49152, help="maximum tokens per row, context plus reply")
    ap.add_argument("--max-target", type=int, default=12288, help="maximum reply tokens per row")
    ap.add_argument("--workers", type=int, default=48, help="encoding processes (two threads each); the output "
                    "does not depend on it")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    why, lens, tgts = collections.Counter(), [], []
    lines = open(os.path.join(a.data, "train.jsonl")).readlines()
    with Pool(a.workers, initializer=_init, initargs=(a.model, a.max_len, a.max_target)) as pool, \
            open(os.path.join(a.data, "train_ok.jsonl"), "w") as out:
        for line, r, n, t in pool.imap(_one, lines, chunksize=8):      # imap keeps the input order
            why[r] += 1
            if r == "ok":
                out.write(line)
                lens.append(n); tgts.append(t)
    q = lambda v, f: sorted(v)[int(f * (len(v) - 1))] if v else 0
    errors = sum(v for k, v in why.items() if k.startswith("error:"))
    rep = {"rows": len(lines), **why, "errors": errors, "tokens_total": sum(lens), "len_median": q(lens, .5),
           "len_p95": q(lens, .95), "len_max": max(lens or [0]), "target_median": q(tgts, .5),
           "target_p95": q(tgts, .95), "target_max": max(tgts or [0])}
    json.dump(rep, open(os.path.join(a.data, "check_rows.json"), "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
