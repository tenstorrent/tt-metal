# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill time of a multi-turn conversation alone on the mesh (concurrency 1, prefix caching), with and without the
row split's prefix snapshot (Qwen38FlashNextForCausalLM.split_snapshot_at), on the Galaxy with real weights.

An agentic conversation (terminal-bench runs at concurrency 1) sends turn after turn, each its previous prompt plus a
few K tokens. A turn alone takes the row split when it is estimated faster (run_config.PREFILL_PATH_COSTS); the split
saves no snapshots, so without the split snapshot every following turn splits its whole prompt again. With it, the
split turn stops at a snapshot and the next turns resume from there.

For every --start context the same conversation runs twice through the vLLM wrapper's prefill_forward, with the same
model (warm_up_prefill once, the served switches of tt/run_config.py):
- "whole": every split splits the whole prompt (the behaviour before the split snapshot),
- "snapshot": a split conversation turn leaves a snapshot (the served behaviour).
Turn 1 is --start tokens of real prose (vLLM has nothing cached), every next turn adds --step tokens of the same text
(vLLM's hit: the previous prompt in whole 128-token blocks). Each turn's wall time ends with its host logits, and the
two runs' logits of the same turn are compared (PCC): both prefill the same prompt.

    python models/demos/qwen38_flash_next/perf/conversation_prefill_timing.py --out generated/conversation_timing

Writes timings.json (every turn of both runs) and prints a table per --start and the totals.
"""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch

from models.demos.qwen38_flash_next.perf.bench import close_mesh, long_text_tokens, open_mesh

VLLM_SLOT = 0
BLOCK = 128  # vLLM's KV block: its hit is whole blocks


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="32768,131072", help="turn-1 context lengths, comma-separated")
    p.add_argument("--turns", type=int, default=6, help="turns per conversation (turn 1 included)")
    p.add_argument("--step", type=int, default=2000, help="tokens each turn adds")
    p.add_argument("--n-layers", type=int, default=None, help="first n decoder layers (default: all 48)")
    p.add_argument("--max-seq-len", type=int, default=None, help="KV length (default: room for the longest turn)")
    p.add_argument("--snapshots", type=int, default=4, help="prefix snapshots per chip")
    p.add_argument("--out", type=Path, help="output directory (default: generated/conversation_timing/<time>)")
    a = p.parse_args(argv)
    a.start = [int(x) for x in a.start.split(",") if x]
    return a


def longest(a):
    return max(a.start) + (a.turns - 1) * a.step


def default_max_seq_len(a, split_step):
    """Room for the longest turn: its row split pads the last step to a whole step, and a prompt ends before it."""
    return -(-(longest(a) + 1) // split_step) * split_step + split_step


def build(mesh, a):
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
    from models.demos.qwen38_flash_next.tt.qwen38_vllm import Qwen38FlashNextForCausalLM

    args = Qwen38FlashNextModelArgs(mesh, max_batch_size=1, max_seq_len=a.max_seq_len)
    model = Qwen38FlashNextModel(
        mesh,
        args,
        args.checkpoint(),
        n_layers=a.n_layers,
        cache_dir=args.weight_cache_path(),
        slot_users=True,
        prefix_snapshots=a.snapshots,
    )
    return model, Qwen38FlashNextForCausalLM(model, per_lane=model.cols)


def pcc(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()))


def conversation(wrapper, text, start, turns, step, snapshot):
    """One conversation from a clean slate -> [{turn, tokens, cached, path, seconds}], [logits per turn]."""
    model = wrapper.model
    model.slots.live[:] = False
    model.prefix_cache.clear()  # nothing of the other run may be resumed
    if snapshot:
        wrapper.__dict__.pop("split_snapshot_at", None)  # the class's: a split conversation turn leaves a snapshot
    else:
        wrapper.split_snapshot_at = lambda n, cached: 0  # every split splits the whole prompt
    rows, logits = [], []
    cached = 0
    for t in range(turns):
        n = start + t * step
        prompt = text[:n]
        t0 = time.perf_counter()
        out = wrapper.prefill_forward(
            prompt[None].to(torch.int32),
            page_table=None,
            kv_cache=[],
            prompt_lens=[n],
            start_pos=torch.tensor([cached], dtype=torch.int32),
            empty_slots=[VLLM_SLOT],
            occupied_slots=[],
        )
        seconds = time.perf_counter() - t0
        d = wrapper.row_split_decision
        path = "slot prefill" if d is None else str(d).removeprefix("path ").split(" (")[0]
        rows.append({"turn": t + 1, "tokens": n, "cached": cached, "path": path, "seconds": seconds})
        logits.append(out[0, 0].float())
        print(
            f"  {'snapshot' if snapshot else 'whole':8} turn {t + 1}: {n:>7} tokens, cached {cached:>7}: "
            f"{seconds:7.2f} s  {path}"
        )
        cached = n // BLOCK * BLOCK
    return rows, logits


def main(argv=None):
    a = parse_args(argv)
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    from transformers import AutoTokenizer

    from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK_TOKENS

    if a.max_seq_len is None:
        a.max_seq_len = default_max_seq_len(a, 8 * PREFILL_CHUNK_TOKENS)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = a.out or Path(__file__).resolve().parents[4] / "generated/conversation_timing" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"output: {out_dir}, max_seq_len {a.max_seq_len}")
    tokenizer = AutoTokenizer.from_pretrained(os.environ["HF_MODEL"])
    text = long_text_tokens(tokenizer, 1, longest(a))[0]
    result = {"argv": sys.argv, "setup": {k: str(v) for k, v in vars(a).items()}, "runs": {}}

    mesh = open_mesh()
    try:
        t0 = time.perf_counter()
        model, wrapper = build(mesh, a)
        result["setup"]["load_s"] = time.perf_counter() - t0
        result["warm_up_prefill"] = model.warm_up_prefill()
        print(f"warm-up: {result['warm_up_prefill']}")
        for start in a.start:
            print(f"conversation from {start} tokens, {a.turns} turns of +{a.step}:")
            whole, whole_logits = conversation(wrapper, text, start, a.turns, a.step, snapshot=False)
            snap, snap_logits = conversation(wrapper, text, start, a.turns, a.step, snapshot=True)
            for row, x, y in zip(snap, whole_logits, snap_logits):
                row["pcc_vs_whole"] = pcc(x, y)
            result["runs"][start] = {"whole": whole, "snapshot": snap}
    finally:
        (out_dir / "timings.json").write_text(json.dumps(result, indent=2, default=str))
        close_mesh(mesh)

    print()
    for start, run in result["runs"].items():
        print(f"from {start} tokens, +{a.step} per turn ({a.turns} turns):")
        print(f"  {'turn':>4} {'tokens':>8} {'whole':>9} {'snapshot':>9}  {'PCC':>8}  snapshot path")
        for w, s in zip(run["whole"], run["snapshot"]):
            print(
                f"  {w['turn']:>4} {w['tokens']:>8} {w['seconds']:8.2f}s {s['seconds']:8.2f}s  "
                f"{s['pcc_vs_whole']:.6f}  {s['path']}"
            )
        tw = sum(r["seconds"] for r in run["whole"][1:])
        ts = sum(r["seconds"] for r in run["snapshot"][1:])
        print(
            f"  turns 2-{a.turns}: whole {tw:.1f} s, snapshot {ts:.1f} s -> {tw / ts:.2f}x " f"({tw - ts:+.1f} s saved)"
        )
    print(f"written: {out_dir / 'timings.json'}")


if __name__ == "__main__":
    main()
