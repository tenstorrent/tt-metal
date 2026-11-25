# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Why does the split conversation turn (row split to q, snapshot_slot, prefill_slots resumed from q) drift from a
full prefill on some prompts? On the Galaxy with real weights, against a full slot prefill from 0 ("ref").

Every --survey length (prefixes of the real prose of perf/conversation_prefill_timing.py), q the last prefill_chunk
position leaving 3 tokens:
- split: prefill_slot_split of the whole prompt (the split's own drift from ref),
- split_snapshot: the split conversation turn.
Every --hybrid length also separates the two things a resume from q takes over from what ran before it:
- state_slot__caches_split: the GDN / PLE state at q from a slot prefill (a snapshot of it), the attention KV and QSA
  caches of positions < q from a row split,
- state_split__caches_slot: the state at q from a row split (snapshot_slot), the caches from a slot prefill,
- prefix_split_vs_slot: the last-token logits of the q-token prefix itself, row split vs slot prefill.
Whichever hybrid drifts like split_snapshot carries the fault. Metrics against ref: PCC, KL(ref || x) of the softmax,
top-1 agreement, top-5 overlap. Writes diag.json.

The state_slot__caches_split hybrid re-registers, after the split, the host record of a snapshot entry that the
split's index.overwritten() forgot: the entry's device contents are untouched by a split (GDN _snapshots, PLE
_ple_snapshots are separate tensors), only the host index dropped it. Diagnostic only.

    python models/demos/qwen38_flash_next/perf/split_snapshot_diag.py --out generated/split_snapshot_diag
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from models.demos.qwen38_flash_next.perf.bench import close_mesh, long_text_tokens, open_mesh
from models.demos.qwen38_flash_next.perf.conversation_prefill_timing import build, pcc
from models.demos.qwen38_flash_next.tt.prefix_cache import MIN_RECOMPUTE

SLOT = 0
TEXT_TOKENS = 141072  # the conversation run's text length: the same prose, so the same prompts


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--survey", default="34768,36768,38768,40768,42768,44768", help="prompt lengths, comma-separated")
    p.add_argument("--hybrid", default="38768,40768", help="lengths that also run the hybrids, comma-separated")
    p.add_argument("--max-seq-len", type=int, default=163840, help="KV length (default: the conversation run's)")
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--snapshots", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.survey = [int(x) for x in a.survey.split(",") if x]
    a.hybrid = [int(x) for x in a.hybrid.split(",") if x]
    return a


def fresh(model):
    model.slots.live[:] = False
    model.prefix_cache.clear()


def compare(ref, x):
    lp, lq = torch.log_softmax(ref.double(), -1), torch.log_softmax(x.double(), -1)
    top5 = len(set(ref.topk(5).indices.tolist()) & set(x.topk(5).indices.tolist()))
    return {
        "pcc": pcc(ref, x),
        "kl": float((lp.exp() * (lp - lq)).sum()),
        "top1_same": int(ref.argmax()) == int(x.argmax()),
        "top5_overlap": top5,
    }


def survey(model, prompt, q):
    fresh(model)
    ref = model.prefill_slots({SLOT: prompt})[SLOT].float()
    fresh(model)
    split = model.prefill_slot_split(SLOT, prompt).float()
    fresh(model)
    model.prefill_slot_split(SLOT, prompt[:q])
    model.snapshot_slot(SLOT)
    split_snapshot = model.prefill_slots({SLOT: prompt}, start=q)[SLOT].float()
    return ref, {"split": split, "split_snapshot": split_snapshot}


def hybrids(model, prompt, q):
    index = model.prefix_cache
    chip = model.slots.chip(SLOT)
    out = {}
    # State from a slot prefill, caches from a split.
    fresh(model)
    prefix_slot = model.prefill_slots({SLOT: prompt[:q]}, save_at={SLOT: {q: {"end"}}})[SLOT].float()
    i = index.find(chip, q)
    entry = index.entries[chip][i]
    model.slots.free(SLOT)
    prefix_split = model.prefill_slot_split(SLOT, prompt[:q]).float()  # index.overwritten(): the entry is forgotten
    index.entries[chip][i] = entry  # its device contents are the slot prefill's state at q (see the module doc)
    out["state_slot__caches_split"] = model.prefill_slots({SLOT: prompt}, start=q)[SLOT].float()
    # State from a split, caches from a slot prefill.
    fresh(model)
    model.prefill_slot_split(SLOT, prompt[:q])
    model.snapshot_slot(SLOT)
    model.slots.free(SLOT)
    model.prefill_slots({SLOT: prompt[:q]})  # rewrites the caches; begin() keeps the entry at q (the prefix is shared)
    assert index.find(chip, q) is not None, "the split's snapshot was dropped"
    model.slots.free(SLOT)
    out["state_split__caches_slot"] = model.prefill_slots({SLOT: prompt}, start=q)[SLOT].float()
    return out, prefix_slot, prefix_split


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
        chunk = model.prefill_chunk
        for n in sorted(set(a.survey) | set(a.hybrid)):
            prompt = text[:n]
            q = (n - MIN_RECOMPUTE) // chunk * chunk
            ref, paths = survey(model, prompt, q)
            rows = {name: compare(ref, x) for name, x in paths.items()}
            if n in a.hybrid:
                mixed, prefix_slot, prefix_split = hybrids(model, prompt, q)
                rows.update({name: compare(ref, x) for name, x in mixed.items()})
                rows["prefix_split_vs_slot"] = compare(prefix_slot, prefix_split)
            result["prompts"][n] = {"q": q, "rows": rows}
            print(f"\n{n} tokens, q {q} (against ref: a full slot prefill from 0):")
            for name, c in rows.items():
                print(
                    f"  {name:28} PCC {c['pcc']:.6f}  KL {c['kl']:.5f}  top-1 {'same' if c['top1_same'] else 'DIFF'}"
                    f"  top-5 {c['top5_overlap']}/5"
                )
    finally:
        (a.out / "diag.json").write_text(json.dumps(result, indent=2, default=str))
        close_mesh(mesh)
    print(f"written: {a.out / 'diag.json'}")


if __name__ == "__main__":
    main()
