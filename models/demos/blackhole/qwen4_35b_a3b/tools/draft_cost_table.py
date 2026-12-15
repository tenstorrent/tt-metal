# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: per-op cost table of the Dflash2 draft on one chip (tp 4, B = 4, K = 7) from the MEASURED program counts of ``draft_op_count.py`` (simulator runs at 1 and 2 layers:
per-layer = difference) and the real shapes. Modelled microseconds are [E]: 12 us per program (the plan's dispatch-bound convention for tiny tensors: ~250-300 programs = 3-4 ms) plus the
DRAM-bound excess of the big weight reads (460 GB/s per chip, the measured lm_head rate: 127 MB bf8 in 276 us). Fused-op scenarios replace measured stock programs by one program each.

    python tools/draft_cost_table.py OPCOUNT_L1.json OPCOUNT_L2.json [FUSED_L1.json FUSED_L2.json ...] > DRAFT_COST.md

The optional pair is ``draft_op_count.py ... LAYERS all`` (``DraftFused``): its MEASURED programs replace the modelled S2 row.
"""

import json
import sys

BW = 460e3  # bytes per us per chip
T_PROG = 12.0  # us per program (dispatch-bound floor, tiny tensors)
LAYERS = 5
MB = 1e6


def per_layer(a, b, stage, prefix=None):
    keys = set(a[stage]) | set(b[stage])
    return {k: b[stage].get(k, 0) - a[stage].get(k, 0) for k in keys if (prefix is None or k.startswith(prefix))}


LAUNCH = (
    "matmul",
    "multiply",
    "add",
    "rms_norm",
    "softmax",
    "silu",
    "typecast",
    "transpose",
    "permute",
    "concat",
    "slice",
    "embedding",
    "topk",
    "to_layout",
    "fused_dyn_conv",
    "fused_draft_ring",
    "fused_head_shuffle",
    "scaled_dot_product_attention",
    "addcmul",
)


def progs(c):
    return sum(v for k, v in c.items() if k.split(".")[1] in LAUNCH)


def measured(f1, f2):
    """Programs of one 5-layer round from two layer-count runs (per layer = difference), stage by stage."""
    a, b = json.load(open(f1)), json.load(open(f2))
    out = {}
    for st in ("append", "block"):
        per = progs(b[st]) - progs(a[st])
        out[st] = (progs(a[st]) - per, per)
    out["selector"] = (progs(a["selector"]), 0)
    return out, a, b


def main(f1, f2, *gs):
    a, b = json.load(open(f1)), json.load(open(f2))
    out = []
    P = out.append
    app_l = per_layer(a, b, "append")
    blk_l = per_layer(a, b, "block")
    app_pre = progs(a["append"]) - progs(app_l)
    blk_pre = progs(a["block"]) - progs(blk_l)
    sel = progs(a["selector"])
    conv_l = (
        sum(v for k, v in blk_l.items() if k.startswith("_conv_core.")) + 8 + 12
    )  # + the 8 delta matmuls and the 12 expand / shift matmuls (mm.matmul of conv / _conv_core)
    ring_blk_l = sum(v for k, v in blk_l.items() if k.startswith("ring_write."))
    ring_app_l = sum(v for k, v in app_l.items() if k.startswith("ring_write."))
    walk = 1
    tot = lambda extra=0: app_pre + blk_pre + LAYERS * (progs(app_l) + progs(blk_l)) + sel + walk + extra
    s0 = tot()
    s1 = s0 - LAYERS * (conv_l - 4)  # one fused dyn_conv program per conv (4 per layer)
    s2 = s1 - LAYERS * (
        ring_blk_l + ring_app_l - 4
    )  # one fused draft_ring write per K / V write (4 per layer: 2 block + 2 context)
    attn_l = sum(v for k, v in blk_l.items() if k.startswith("attention.") and k.split(".")[1] in LAUNCH)
    s3 = s2 - LAYERS * (
        attn_l - 1
    )  # + one fused ring attention (qk, scale, mask, softmax, pv, head shuffles) per layer
    # DRAM-bound excess of the big reads (bytes / 460 GB/s above the 12 us floor), real tp-4 shapes
    ex = lambda mb: max(0.0, mb * MB / BW - T_PROG)
    layer_ex = 3 * ex(6.29) + 0  # gate, up, down (6.29 MB each)
    fixed_ex = ex(41.94) + ex(135.5)  # fc 21M weights replicated, draft lm_head pass (bf8 shard 62080 x 2048)
    ring_ex = 20 * 2.0  # ring_write add: 6.4 MB moved = 14 us
    base_ex = fixed_ex + LAYERS * layer_ex
    t = lambda n, extra: (n * T_PROG + extra) / 1000.0
    P("## K-E phase 1: per-op cost of the draft on one chip (tp 4, B = 4, K = 7) [measured counts, modelled us = E]\n")
    P("| stage | programs / layer | x layers | fixed | total programs |\n|---|---:|---:|---:|---:|")
    P(
        f"| D5 context append (fc + hidden_norm, per layer: kv matmul, slice, k_norm, rope, 2 ring writes) | {progs(app_l)} | {LAYERS} | {app_pre} | {app_pre + LAYERS * progs(app_l)} |"
    )
    P(
        f"| D6 block (per layer: 4 dynamic convs, qkv, per-head norms, rope, 2 ring writes, ring attention, o_proj, MLP, 2 all-reduces [tp 4]) | {progs(blk_l)} | {LAYERS} | {blk_pre} | {blk_pre + LAYERS * progs(blk_l)} |"
    )
    P(
        f"| selector, batched over all B K = 28 slots (sel matmul, lm_head shard, top-16, candidate / pred ids, 2 codebook gathers, edge matmul, bf16 round, unary add) | | | {sel} | {sel} |"
    )
    P(
        f"| greedy walk, ONE single-core program (`fused/draft_walk`, 7 dependent 64 B lookups per lane, lanes concurrent) | | | {walk} | {walk} |"
    )
    P(f"| **stock-op total** | | | | **{s0}** |\n")
    P(
        "of the %d block programs per layer: dynamic convs %d (4 convs x 8 [2 expand + 1 shift matmul, 3 adds, 2 multiplies] + 8 delta matmuls), ring writes %d (+ %d in D5), attention core %d, rest %d (qkv / o / MLP matmuls, norms, rope, residual adds).\n"
        % (progs(blk_l), conv_l, ring_blk_l, ring_app_l, attn_l, progs(blk_l) - conv_l - ring_blk_l - attn_l)
    )
    P("| scenario | programs | modelled device time | vs G-E2 (<= 4.0 ms, stop > 6.0) |\n|---|---:|---:|---|")
    for name, n, extra in (
        ("S0 stock ops as shipped in dflash2.py", s0, base_ex + ring_ex),
        ("S1 + fused `dyn_conv` (1 program per conv)", s1, base_ex + ring_ex),
        ("S2 + fused `draft_ring` write (8 rows per lane from a slot table)", s2, base_ex),
        ("S3 + fused ring attention", s3, base_ex),
    ):
        ms = t(n, extra)
        P(f"| {name} | {n} | {ms:.2f} ms | {'STOP (> 6.0)' if ms > 6 else 'above gate' if ms > 4 else 'inside gate'} |")
    AR_US = 15.38  # stock all_reduce [32, 2048] bf16 on the 1x4 ring, measured (TARGETS.md D-CCL, b0/ccl_p4_ring.jsonl) [M]; 10 per round (2 per layer x 5)
    for g1, g2 in zip(gs[0::2], gs[1::2]):
        m, ga, gb = measured(g1, g2)
        n = sum(pre + LAYERS * per for pre, per in m.values()) + walk
        tag = g1.rsplit("/", 1)[-1].replace("ke_opcount_", "").replace("_L1.json", "")
        ms = t(n, base_ex)
        P(
            f"| MEASURED `DraftFused` `{tag}` (draft_op_count on ttsim: D5 {m['append'][0]} + {LAYERS} x {m['append'][1]}, D6 {m['block'][0]} + {LAYERS} x {m['block'][1]}, selector {m['selector'][0]}, walk 1) | {n} | {ms:.2f} ms (+ 10 AR {10 * AR_US / 1e3:.2f} = **{ms + 10 * AR_US / 1e3:.2f} ms**) | {'inside gate' if ms + 10 * AR_US / 1e3 <= 4 else 'above gate'} |"
        )
    sel_ms = t(sel + walk, ex(135.5))
    serial = (
        sel + 6 * 7
    )  # a per-step stock walk: one-hot row select, argmax, one-hot, candidate pick, 2 casts = 6 programs x 7 steps
    P(
        f"\nbatched candidates + walk: {sel + walk} programs, modelled {sel_ms:.2f} ms (the draft lm_head pass alone is {135.5 * MB / BW:.0f} us of it, bf8 shard 135.5 MB); the serial alternative with stock ops per step = {serial} programs, {t(serial + walk - 1, ex(135.5)):.2f} ms: the single-core walk saves {(serial - sel) * T_PROG / 1000:.2f} ms [E]."
    )
    P(
        f"weights per chip: layers 5 x 28.35 MB + fc 41.9 MB = 183.7 MB (+ codebooks 63.6 MB, not read per round beyond 112 rows x 2): DRAM floor {183.7 * MB / BW:.0f} us; the stock path is program-count bound (S0), not byte bound."
    )
    P(
        "host-staged tables of the stock path (ring hit / keep for D5 and the block, additive mask): about 2.7 MB per round H2D; replaced by a [32] slot table + device-built mask in phase 2 (not in the programs above)."
    )
    print("\n".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
