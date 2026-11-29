# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced acceptance of the DFly2 drafter (CPU reference) vs the device DSpark drafter on one greedy stream.

Input: a dump from ``test_dspark_spec.py`` with ``DEEPSEEK_V4_SPEC_DFLY_DUMP``. For every frontier ``f`` (last accepted
position) DFly2 drafts from ``x_{f+1}`` with the target's context at row ``f``; a greedy round accepts the leading
drafts equal to the stream. Rounds are then replayed from the prompt's end with ``k`` drafts verified per round.

    python -m models.experimental.deepseek_v41_flash.tests.dfly2_acceptance <dump.pt> [--topk 0] [--limit N]
"""

from __future__ import annotations

import argparse
import os
import time

import torch

from models.experimental.deepseek_v41_flash.tests.dfly2_reference import (
    BLOCK,
    TARGET_LAYERS,
    WINDOW,
    DFly2Reference,
    DraftContext,
    draft_jacobi,
)

DFLY_DIR = "/big_home/ttuser/smanoj/cache/dfly2_b6"


def accepted(drafts, stream, start):
    m = 0
    while m < len(drafts) and start + m < len(stream) and drafts[m] == stream[start + m]:
        m += 1
    return m


def rounds(lengths: dict, first: int, last: int, k: int) -> tuple[float, list[int]]:
    """Replay greedy rounds from frontier ``first``: tokens per round, and the histogram of accepted drafts."""
    f, toks, hist = first, [], [0] * (k + 1)
    while f in lengths and f < last:
        m = min(lengths[f], k)
        hist[m] += 1
        toks.append(m + 1)
        f += m + 1
    return sum(toks) / max(len(toks), 1), hist


def context(dump, f: int):
    A = f + 1
    keys = []
    for li in TARGET_LAYERS:
        window = dump["ring"][li][max(0, A - WINDOW) : A]
        glob = dump["dense_kv"][:A] if bool(dump["dense"][f]) else dump["sel"][li][f].float()
        keys.append(torch.cat([window, glob]))
    return DraftContext(keys=keys, hidden=dump["hidden"][f], prev_token=int(dump["tokens"][f]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument(
        "--device-check",
        action="store_true",
        help="the dump's drafts are the device DFly2's: compare them with the CPU drafter on the frontiers that end a "
        "teacher-forced block (the device drafts there read the target's rings as a round would)",
    )
    ap.add_argument("--jacobi", type=int, default=0, help="the chain as this many parallel sweeps (0: sequential)")
    ap.add_argument("--guess", default="mask", choices=("mask", "base"))
    ap.add_argument("--k", type=int, default=0, help="drafts per block (default BLOCK - 1)")
    ap.add_argument("--rows", type=int, default=4, help="the dump's verify block rows")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dump = torch.load(args.dump)
    stream = dump["tokens"].tolist()
    n_prompt = dump["n_prompt"]

    from models.experimental.deepseek_v41_flash.tt.config import DEFAULT_MODEL_DIR, dequantized
    from models.experimental.deepseek_v4_flash.tt.weight_loader import DeepseekV4WeightLoader

    loader = DeepseekV4WeightLoader(DEFAULT_MODEL_DIR)
    t0 = time.perf_counter()
    embed = dequantized(loader, "embed.weight")().float()
    head = dequantized(loader, "head.weight")().float()
    head_quant = {"bf4": 3, "bf8": 7}.get(os.environ.get("DEEPSEEK_V41_DFLY2_REF_HEAD_QUANT", ""))
    if head_quant:  # the device's lm_head (the target's, block-float)
        from models.experimental.deepseek_v41_flash.tests.dfly2_reference import block_float

        head = torch.cat([block_float(c, head_quant).float() for c in head.split(8192)])
    ref = DFly2Reference(DFLY_DIR, embed, head)
    print(f"loaded in {time.perf_counter() - t0:.0f}s", flush=True)

    frontiers = list(range(n_prompt - 1, len(stream) - 2))
    if args.device_check:
        frontiers = [f for f in frontiers if f % args.rows == args.rows - 1 and f in dump["dspark"]]
    if args.limit:
        frontiers = frontiers[: args.limit]
    dfly, dsp, cpu_drafts = {}, {}, {}
    t0 = time.perf_counter()
    for i, f in enumerate(frontiers):
        if args.jacobi:
            drafts = draft_jacobi(
                ref, stream[f + 1], f + 1, context(dump, f), k=args.k or BLOCK - 1, passes=args.jacobi, guess=args.guess
            )
        else:
            drafts = ref.draft(stream[f + 1], f + 1, context(dump, f), k=args.k or BLOCK - 1, topk=args.topk)
        cpu_drafts[f] = drafts
        dfly[f] = accepted(drafts, stream, f + 2)
        if f in dump["dspark"]:
            dsp[f] = accepted(dump["dspark"][f], stream, f + 2)
        if i % 20 == 0:
            print(
                f"{i}/{len(frontiers)} f={f} dfly {drafts} -> {dfly[f]}  dspark -> {dsp.get(f)}  "
                f"({(time.perf_counter() - t0) / (i + 1):.1f}s/frontier)",
                flush=True,
            )
    tag = f"j{args.jacobi}{args.guess}k{args.k}" if args.jacobi else f"topk{args.topk}"
    torch.save({"drafts": cpu_drafts}, args.dump + f".dfly_cpu_{tag}_b{BLOCK}.pt")
    if args.device_check:
        same = [f for f in frontiers if cpu_drafts[f] == dump["dspark"][f][: len(cpu_drafts[f])]]
        first = [f for f in frontiers if cpu_drafts[f][0] == dump["dspark"][f][0]]
        print(
            f"device vs CPU DFly2: {len(same)}/{len(frontiers)} frontiers all 5 drafts equal, first draft equal "
            f"{len(first)}/{len(frontiers)}; device accepted mean {sum(dsp.values()) / len(dsp):.3f}, "
            f"CPU {sum(dfly.values()) / len(dfly):.3f}"
        )
        return
    last = frontiers[-1]
    for name, lengths, ks in (("dfly2", dfly, (3, 4, 5)), ("dspark", dsp, (3, 4))):
        if not lengths:
            continue
        p = [sum(lengths[f] >= j for f in lengths) / len(lengths) for j in range(1, 6)]
        print(f"{name}: teacher-forced P(first j right) {[round(x, 3) for x in p]}")
        for k in ks:
            tau, hist = rounds(lengths, n_prompt - 1, last, k)
            print(f"{name} k={k}: {tau:.3f} tokens/round, accepted-draft histogram {hist}")


if __name__ == "__main__":
    main()
