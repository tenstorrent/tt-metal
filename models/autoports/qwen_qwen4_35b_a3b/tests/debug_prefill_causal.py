#!/usr/bin/env python3
"""Causality bisect / permanent causal test (--check --t1 200 --t2 210: rows < t1 must be bit-exact
when the padded length is the same; future tokens in the padding rows must not leak). Sparse lengths too
(--check --t1 2300 --t2 2304, --t1 4000 --t2 4096: QSA sparse positions > 2048, top-k over the context bucket).
Causality bisect: one-shot prefills of the same prompt at lengths T1 < T2 (fresh slots); per layer, the hyper
state, attention output, MoE output and MoE routing over the shared prefix rows [0, T1).
Run through tools/devjob.sh:  python -u tests/debug_prefill_causal.py [--t1 200 --t2 256]"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "tt"))
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", type=int, default=200)
    ap.add_argument("--t2", type=int, default=256)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--check", action="store_true", help="permanent test: require bit-exact prefix rows (same Tp)")
    a = ap.parse_args()
    base = torch.load("/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt")["tokens"].tolist()
    toks = base[:256] + base[1000:1050] if a.t2 <= 306 else (base + base[::-1])[: a.t2]
    assert len(toks) >= a.t2
    mesh = open_q4_mesh(50000000)
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
    try:
        W = Qwen4Weights(mesh).load_all(verbose=False)
        mb = max(8, 1 << (-(-a.t2 // 64) - 1).bit_length())  # blocks of the context bucket (power of two)
        st = Qwen4State(mesh, W.cfg, num_blocks=2 * mb + 8, max_blocks_per_user=mb)
        P = Qwen4Prefill(mesh, W, st, max_chunk=max(4096, a.t2))
        runs = {}
        for slot, T in ((0, a.t1), (1, a.t2)):
            st.page_table[slot] = np.arange(8 + slot * mb, 8 + (slot + 1) * mb)
            ctx = {}
            h = P.prepare(toks[:T], slot, 0, ctx)
            rec = []
            for li in range(a.layers):
                dbg = {}
                P.dbg = {}
                h = P.layer(li, h, ctx, dbg)
                ids = P.dbg.get("moe_ids", {}).get(li)
                # long lengths: the 8192-wide hyper state every 8th layer only (host RAM)
                keep_h = a.t1 <= 512 or li % 8 == 7 or li == a.layers - 1
                rec.append(
                    dict(
                        h=host(h)[0, 0, : a.t1].clone() if keep_h else None,
                        attn=host(dbg["attn_out"])[0, 0, : a.t1].clone(),
                        attn_in=host(dbg["attn_in"])[0, 0, : a.t1].clone(),
                        moe_in=host(dbg["moe_in"])[0, 0, : a.t1].clone(),
                        moe=host(dbg["moe_out"])[0, 0, : a.t1].clone(),
                        ids=None if ids is None else np.sort(ids[: a.t1], 1),
                    )
                )
            P.dbg = None
            runs[T] = rec
        r1, r2 = runs[a.t1], runs[a.t2]
        worst = 0.0
        for li in range(a.layers):
            x, y = r1[li], r2[li]
            ks = [k for k in ("h", "attn", "attn_in", "moe_in", "moe") if x[k] is not None]
            worst = max([worst] + [float((x[k] - y[k]).abs().max()) for k in ks])
            flips = int((x["ids"] != y["ids"]).any(1).sum()) if x["ids"] is not None else -1
            hb = x["h"] is not None and a.t1 <= 512
            blk = [round(rel(x["h"][b : b + 64], y["h"][b : b + 64]), 4) for b in range(0, a.t1 - 63, 64)] if hb else []
            rh = rel(x["h"], y["h"]) if x["h"] is not None else float("nan")
            print(
                f"L{li:2d} {W.layers[li].kind}: attn_in {rel(x['attn_in'], y['attn_in']):.2e} "
                f"attn_out {rel(x['attn'], y['attn']):.2e} moe_in {rel(x['moe_in'], y['moe_in']):.2e} "
                f"moe_out {rel(x['moe'], y['moe']):.2e} hyper {rh:.2e} route-flip tokens {flips} "
                f"hyper per 64-block {blk}",
                flush=True,
            )
        if a.check:
            same_tp = P.padded_len(a.t1) == P.padded_len(a.t2)
            assert same_tp, "--check needs t1, t2 with the same padded length"
            print(
                f"causal prefix check {a.t1} vs {a.t2} (Tp {P.padded_len(a.t2)}): worst max |diff| {worst:.3e} -> {'PASS' if worst == 0.0 else 'FAIL'}",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
