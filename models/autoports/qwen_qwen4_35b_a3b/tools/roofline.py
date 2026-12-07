# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Decode DRAM floor and prefill FPU floor for Qwen4-35B-A3B on a 1x4 Blackhole mesh (TP=4).

Usage:
  python roofline.py                       # tables for run_spec batches/contexts/prefill lengths
  python roofline.py --step-ms 3.1 --batch 1 --ctx 32768   # utilization of a measured step
Bytes are per chip per decode step under the port's sharding (every matrix split 4 ways; GDN heads and QSA heads split
4 ways; KV heads 2 -> each chip reads one KV head; indexer keys split by sequence over the 4 chips).
"""
import argparse
import json
import math
import os

H = 2048
L = 40
N_QSA = 10
N_GDN = 30
VOCAB = 248320
CHIPS = 4
DRAM_BPS = 512e9

DT = {"bf16": 2.0, "bf8": 1088 / 1024, "bf4": 576 / 1024, "fp32": 4.0}

# params per weight class (whole model, not per chip)
GR = 2 * (256 * 4 * H) + 4 * 4 * H  # down + up + inject
P = {
    "gr": L * 2 * GR + (2 * 256 * 4 * H),  # 80 residual reads + final mixer
    "gdn": N_GDN * (8192 * H + 4096 * H + 2 * 32 * H + H * 4096),
    "qsa": N_QSA * (8192 * H + 2 * 512 * H + H * 4096 + 640 * H),
    "router": L * 256 * H,
    "shared": L * (3 * 512 * H + H),
    "expert": 3 * 512 * H,  # one routed expert, one layer
    "lm_head": VOCAB * H,
    "ple": 8192 * H + H * H,
}


def expected_union(batch, k=8, n=256):
    return n * (1 - (1 - k / n) ** batch)


def decode_bytes(batch, ctx, prec, union=None):
    """bytes per chip per step, by part."""
    u = union if union is not None else expected_union(batch)
    d = {}
    d["gr"] = P["gr"] * DT[prec["gr"]] / CHIPS
    d["gdn"] = P["gdn"] * DT[prec["dense"]] / CHIPS
    d["qsa_w"] = P["qsa"] * DT[prec["dense"]] / CHIPS
    d["router"] = P["router"] * DT[prec["router"]] / CHIPS
    d["shared"] = P["shared"] * DT[prec["dense"]] / CHIPS
    d["experts"] = L * u * P["expert"] * DT[prec["expert"]] / CHIPS
    d["lm_head"] = P["lm_head"] * DT[prec["lm_head"]] / CHIPS
    d["ple"] = P["ple"] * DT[prec["dense"]] / CHIPS
    # recurrent state: GDN 32 heads x128x128 per layer (8 heads per chip), read once per step per user
    d["gdn_state"] = batch * N_GDN * (32 // CHIPS) * 128 * 128 * DT[prec["state"]]
    # KV: per QSA layer per user: selected tokens (<= 2048 + 3 tail) of one KV head (k and v, 256 each) per chip,
    # plus indexer pooled keys (ctx/4 groups x 128) split by sequence over chips.
    sel = min(ctx, 2051)
    d["kv"] = batch * N_QSA * sel * 2 * 256 * DT[prec["kv"]]
    d["indexer_k"] = batch * N_QSA * (ctx / 4) * 128 * DT[prec.get("idx", prec["kv"])] / CHIPS
    return d


def program_bytes(batch, ctx, prec, union=None):
    """bytes per chip per step, by decode program (one GDN layer, one QSA layer, the PLE program, the head) and by
    part inside it: the per-program split of decode_bytes (40 GDN/QSA layers + PLE + head sum to its total)."""
    u = union if union is not None else expected_union(batch)
    dn, gr, ex = DT[prec["dense"]], DT[prec["gr"]], DT[prec["expert"]]
    common = {
        "gr_attn": GR * gr / CHIPS,
        "gr_mlp": GR * gr / CHIPS,
        "router": 256 * H * DT[prec["router"]] / CHIPS,
        "shared": (3 * 512 * H + H) * dn / CHIPS,
        "experts": u * P["expert"] * ex / CHIPS,
    }
    gdn = {"gdn_w": P["gdn"] / N_GDN * dn / CHIPS, "gdn_state": batch * (32 // CHIPS) * 128 * 128 * DT[prec["state"]]}
    sel = min(ctx, 2051)
    qsa = {
        "qsa_w": P["qsa"] / N_QSA * dn / CHIPS,
        "kv": batch * sel * 2 * 256 * DT[prec["kv"]],
        "indexer_k": batch * (ctx / 4) * 128 * DT[prec.get("idx", prec["kv"])] / CHIPS,
    }
    return {
        "gdn_layer": {**common, **gdn},
        "qsa_layer": {**common, **qsa},
        "ple": {"ple": P["ple"] * dn / CHIPS},
        "head": {"final_mix": 2 * 256 * 4 * H * gr / CHIPS, "lm_head": P["lm_head"] * DT[prec["lm_head"]] / CHIPS},
    }


def prefill_tiles(Ltok, union_tokens_per_expert=None):
    """Tile matmuls on the busiest chip for a prompt of Ltok tokens (TP=4 split of every projection)."""
    m = math.ceil(Ltok / 32)
    t = lambda M, K, N: M * math.ceil(K / 32) * math.ceil(N / 32)  # noqa: E731
    tiles = 0
    # gated residual reads: down 8192->256, up 256->8192, inject 8192->4 (pad 32): split 4 ways
    tiles += 2 * L * (t(m, 8192, 256) + t(m, 256, 8192) + t(m, 8192, 32)) / CHIPS
    tiles += N_GDN * (t(m, H, 8192) + t(m, H, 4096) + t(m, H, 64) + t(m, 4096, H)) / CHIPS
    tiles += N_QSA * (t(m, H, 8192) + t(m, H, 1024) + t(m, H, 640) + t(m, 4096, H)) / CHIPS
    tiles += L * (t(m, H, 256) + t(m, H, 1024) + t(m, 512, H)) / CHIPS  # router + shared
    # routed: each token hits 8 experts -> 8*Ltok token-expert rows of [2048->1024] and [512->2048]
    rows = math.ceil(8 * Ltok / 32)
    tiles += L * (t(rows, H, 1024) + t(rows, 512, H)) / CHIPS
    # GDN chunked delta rule, chunk 64: per head per chunk ~ (QK^T, intra-chunk solve, state in/out) ~ 6 64x128x128-ish
    nchunk = math.ceil(Ltok / 64)
    tiles += N_GDN * (32 / CHIPS) * nchunk * 6 * t(2, 128, 128)
    # QSA: 4 heads per chip, each query attends min(pos, 2051) keys (QK and PV, d=256); indexer QK over ctx/4 groups
    attended = sum(min(p + 1, 2051) for p in range(0, Ltok, 32)) * 32  # sum over queries
    tiles += N_QSA * 4 * 2 * (attended / 32 / 32) * (256 / 32)
    idx = sum((p + 1) / 4 for p in range(0, Ltok, 32)) * 32
    tiles += N_QSA * 4 * (idx / 32 / 32) * (128 / 32) / CHIPS
    tiles += t(1, H, VOCAB) / CHIPS  # LM head on the last token only
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=os.path.join(os.path.dirname(__file__), "..", "run_spec.json"))
    ap.add_argument("--dense", default="bf8")
    ap.add_argument("--expert", default="bf8")
    ap.add_argument("--gr", default="bf16")
    ap.add_argument("--lm-head", default="bf8")
    ap.add_argument("--kv", default="bf16")
    ap.add_argument("--state", default="fp32")
    ap.add_argument("--idx", default="bf16", help="indexer compressed keys dtype (kept bf16 when K/V go bfp8)")
    ap.add_argument("--step-ms", type=float)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--union", type=float, help="measured distinct experts per layer at this batch")
    ap.add_argument("--aiclk-mhz", type=float, default=1350)
    ap.add_argument("--fpu-cycles", type=float, default=32, help="16/32/48/64 LoFi/HiFi2/HiFi3/HiFi4")
    ap.add_argument("--cores", type=int, default=110)
    ap.add_argument("--prefill-s", type=float)
    ap.add_argument("--len", type=int)
    ap.add_argument("--programs", action="store_true", help="per-program / per-part floors at --batch / --ctx (us)")
    a = ap.parse_args()
    prec = dict(
        dense=a.dense, expert=a.expert, gr=a.gr, router="bf16", lm_head=a.lm_head, kv=a.kv, idx=a.idx, state=a.state
    )
    spec = json.load(open(a.spec))
    if a.programs and a.batch and a.ctx:
        pb = program_bytes(a.batch, a.ctx, prec, a.union)
        tot = 0.0
        for name, parts in pb.items():
            n = {"gdn_layer": N_GDN, "qsa_layer": N_QSA}.get(name, 1)
            sb = sum(parts.values())
            tot += n * sb
            ps = " ".join(f"{k} {v / 1e3:.0f} KB {v / DRAM_BPS * 1e6:.2f} us" for k, v in parts.items())
            print(
                f"b={a.batch} ctx={a.ctx} {name:9s} x{n:2d}: {sb / 1e6:7.3f} MB/chip {sb / DRAM_BPS * 1e6:7.2f} us  [{ps}]"
            )
        ref = sum(decode_bytes(a.batch, a.ctx, prec, a.union).values())
        print(
            f"b={a.batch} ctx={a.ctx} step: {tot / 1e6:.1f} MB/chip {tot / DRAM_BPS * 1e3:.3f} ms (decode_bytes {ref / 1e6:.1f} MB)"
        )
        return
    if a.step_ms and a.batch and a.ctx:
        d = decode_bytes(a.batch, a.ctx, prec, a.union)
        tot = sum(d.values())
        fl = tot / DRAM_BPS * 1e3
        print(
            f"b={a.batch} ctx={a.ctx}: {tot/1e6:.1f} MB/chip floor {fl:.3f} ms, measured {a.step_ms} ms, util {fl/a.step_ms:.3f}"
        )
        return
    if a.prefill_s and a.len:
        tl = prefill_tiles(a.len)
        fl = tl * a.fpu_cycles / (a.cores * a.aiclk_mhz * 1e6)
        print(f"L={a.len}: FPU floor {fl:.3f} s, measured {a.prefill_s} s, util {fl/a.prefill_s:.3f}")
        return
    print("precision:", prec)
    print("\nDecode floor per chip (MB, ms at 512 GB/s):")
    for b in spec["batch_sizes"]:
        for c in spec["decode_contexts"]:
            d = decode_bytes(b, c, prec)
            tot = sum(d.values())
            parts = " ".join(f"{k}={v/1e6:.1f}" for k, v in d.items())
            print(f" b={b:3d} ctx={c:8d}: {tot/1e6:8.1f} MB  {tot/DRAM_BPS*1e3:7.3f} ms   [{parts}]")
    print(f"\nPrefill FPU floor (busiest chip, {a.cores} cores, {a.aiclk_mhz} MHz, {a.fpu_cycles} cyc/tile):")
    for Lt in spec["prefill_lengths"]:
        tl = prefill_tiles(Lt)
        fl = tl * a.fpu_cycles / (a.cores * a.aiclk_mhz * 1e6)
        print(f" L={Lt:8d}: {tl/1e6:10.1f} M tiles  {fl:9.3f} s  ({Lt/fl:,.0f} tok/s)")


if __name__ == "__main__":
    main()
