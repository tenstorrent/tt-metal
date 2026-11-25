# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Last-token logits of the same prompt through every prefill path of a request alone, on the Galaxy with real
weights, compared pairwise: is a difference between two paths ordinary numerics or one path being wrong?

For each --prompts length (prefixes of the real prose of perf/conversation_prefill_timing.py):
- split: prefill_slot_split of the whole prompt,
- slot: prefill_slots from 0 (twice: slot and slot_again, run-to-run determinism),
- resume: prefill_slots resumed from a snapshot that a slot prefill saved where the previous turn of the conversation
  ended (--step tokens before the end, rounded down to prefill_chunk: where the conversation run resumed),
- split_snapshot: the split conversation turn (Qwen38FlashNextForCausalLM.split_snapshot_at): prefill_slot_split to
  the last prefill_chunk position leaving 3 tokens, snapshot_slot, prefill_slots resumed from it.
Prints PCC, top-1 agreement and top-5 overlap for every pair and writes check.json.

    python models/demos/qwen38_flash_next/perf/prefill_path_check.py --out generated/prefill_path_check
"""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

from models.demos.qwen38_flash_next.perf.bench import close_mesh, long_text_tokens, open_mesh
from models.demos.qwen38_flash_next.perf.conversation_prefill_timing import build, pcc

SLOT = 0
TEXT_TOKENS = 141072  # the conversation run's text length: the same prose, so the same prompts


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", default="38768,40768", help="prompt lengths, comma-separated")
    p.add_argument("--max-seq-len", type=int, default=163840, help="KV length (default: the conversation run's)")
    p.add_argument("--step", type=int, default=2000, help="tokens per conversation turn (the conversation run's)")
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--snapshots", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.prompts = [int(x) for x in a.prompts.split(",") if x]
    return a


def fresh(model):
    model.slots.live[:] = False
    model.prefix_cache.clear()


def paths(model, prompt, step):
    n = prompt.numel()
    chunk = model.prefill_chunk
    out = {}
    fresh(model)
    out["split"] = model.prefill_slot_split(SLOT, prompt)
    fresh(model)
    out["slot"] = model.prefill_slots({SLOT: prompt})[SLOT]
    fresh(model)
    out["slot_again"] = model.prefill_slots({SLOT: prompt})[SLOT]
    resume_at = (n - step) // chunk * chunk  # the previous turn's end snapshot
    fresh(model)
    model.prefill_slots({SLOT: prompt[:resume_at]}, save_at={SLOT: {resume_at: {"end"}}})
    model.slots.free(SLOT)
    out["resume"] = model.prefill_slots({SLOT: prompt}, start=resume_at)[SLOT]
    q = (n - 3) // chunk * chunk
    fresh(model)
    model.prefill_slot_split(SLOT, prompt[:q])
    model.snapshot_slot(SLOT)
    out["split_snapshot"] = model.prefill_slots({SLOT: prompt}, start=q)[SLOT]
    return {k: v.float() for k, v in out.items()}, {"resume_at": resume_at, "split_snapshot_at": q}


def compare(x, y):
    top5 = len(set(x.topk(5).indices.tolist()) & set(y.topk(5).indices.tolist()))
    return {"pcc": pcc(x, y), "top1_same": int(x.argmax()) == int(y.argmax()), "top5_overlap": top5}


def main(argv=None):
    a = parse_args(argv)
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    from transformers import AutoTokenizer

    a.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(os.environ["HF_MODEL"])
    text = long_text_tokens(tokenizer, 1, TEXT_TOKENS)[0]
    result = {"argv": sys.argv, "prompts": {}}
    mesh = open_mesh()
    try:
        model, _ = build(mesh, a)
        print(f"warm-up: {model.warm_up_prefill()}")
        for n in a.prompts:
            logits, where = paths(model, text[:n], a.step)
            pairs = {f"{p} vs {q}": compare(logits[p], logits[q]) for p, q in itertools.combinations(logits, 2)}
            top1 = {k: int(v.argmax()) for k, v in logits.items()}
            result["prompts"][n] = {**where, "top1": top1, "pairs": pairs}
            print(
                f"\n{n} tokens (resume at {where['resume_at']}, split snapshot at {where['split_snapshot_at']}), "
                f"top-1 ids {top1}:"
            )
            for name, c in pairs.items():
                print(
                    f"  {name:32} PCC {c['pcc']:.6f}  top-1 {'same' if c['top1_same'] else 'DIFF'}  "
                    f"top-5 overlap {c['top5_overlap']}/5"
                )
    finally:
        (a.out / "check.json").write_text(json.dumps(result, indent=2, default=str))
        close_mesh(mesh)
    print(f"written: {a.out / 'check.json'}")


if __name__ == "__main__":
    main()
