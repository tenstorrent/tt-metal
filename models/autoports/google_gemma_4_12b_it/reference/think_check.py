"""fp32 check of a served reply that skipped thinking: teacher-force the request + "<|channel>thought\\n" + the served
reply through the fp32 CPU reference and report, around the start of the reply, the fp32 probability of each served
token and fp32's top-1. If fp32 also closes the thought channel at once (high p for "<channel|>"), skipping is the
model's own choice at that context; a tiny p means the served path diverged.

  python reference/think_check.py --replies .../replies.jsonl --task b3_p0_343 --out x.pt
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp32_ref  # noqa: E402
from loop_check import HF  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replies", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--before", type=int, default=4)
    ap.add_argument("--after", type=int, default=12)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bf16", action="store_true", help="the checkpoint's bf16 weights (24 GB) instead of fp32")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HF)
    rec = next(json.loads(l) for l in open(a.replies) if json.loads(l).get("task_id") == a.task)
    msgs = rec["request"].get("messages")
    if msgs is None:  # mrcr.py keeps the conversation out of the reply log: rebuild it from the dataset row
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
        import mrcr

        _, part, row = a.task.split("_")
        import pyarrow.parquet as pq

        t = pq.read_table(mrcr.DATA_DIR / "8needle" / f"8needle_{part[1:]}.parquet")
        msgs = json.loads(t.slice(int(row), 1).to_pylist()[0]["prompt"])
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=True)
    head = prompt + "<|channel>thought\n"
    served = "<channel|>" + rec["content"][:300]
    ids = tok(head + served, add_special_tokens=False, return_tensors="pt").input_ids[0]
    n0 = len(tok(head, add_special_tokens=False).input_ids)
    print(
        f"[think] {len(ids)} tokens, reply starts at token {n0}; reasoning_tokens served "
        f"{(rec['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens')}",
        flush=True,
    )
    lo, hi = n0 - 1 - a.before, min(len(ids) - 2, n0 - 1 + a.after)
    import torch

    model = fp32_ref.load_model(threads=a.threads, dtype=torch.bfloat16 if a.bf16 else torch.float32)
    res = fp32_ref.score_sequence(model, ids, list(range(lo, hi + 1)), chunk=1024, out_path=a.out, log=print)
    for k, p in enumerate(range(lo, hi + 1)):
        print(
            f"pos {p:6d} {'*' if p >= n0 - 1 else ' '} next {tok.decode([int(res['target'][k])])!r:14s} "
            f"p_fp32 {float(res['target_lp'][k].exp()):.4f}  fp32 top1 {tok.decode([int(res['top1'][k])])!r:14s} "
            f"entropy {float(res['entropy'][k]):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
