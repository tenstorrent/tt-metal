#!/usr/bin/env python3
"""Measurement only: device time of a traced short prefill (all layers, no head), to bound what tracing buys.
The trace is captured with the routing readbacks replayed from the previous run and every host->device upload
replaced by the device tensor the previous run uploaded (same tokens, so same data); it is NOT a usable served
trace (slot, page table and routing are baked in). Prints untraced wall (layers only) vs traced replay time.
Run through tools/devjob.sh: python -u tests/bound_trace_prefill.py [--lengths 128,512]"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="128,512")
    ap.add_argument("--trace-mb", type=int, default=1024)
    a = ap.parse_args()
    base = torch.load(GOLD)["tokens"].tolist()
    md = open_q4_mesh(trace_region_size=a.trace_mb << 20)
    try:
        W = Qwen4Weights(md)
        W.load_all()
        mb = 64
        st = Qwen4State(md, W.cfg, num_blocks=mb + 8, max_blocks_per_user=mb)
        st.page_table[0] = np.arange(mb)
        P = Qwen4Prefill(md, W, st, max_chunk=4096)
        chip0 = P.chip0
        ft = ttnn.from_torch
        M = {"mode": "rec", "ids": [], "ups": [], "i": 0, "u": 0}

        def chip0_r(t):
            if M["mode"] == "rec":
                r = chip0(t)
                M["ids"].append(r)
                return r
            r = M["ids"][M["i"]]
            M["i"] += 1
            return r

        def ft_r(*x, **k):
            if k.get("device") is None:
                return ft(*x, **k)
            if M["mode"] == "rec":
                r = ft(*x, **k)
                M["ups"].append(r)
                return r
            r = M["ups"][M["u"]]
            M["u"] += 1
            return r

        P.chip0 = chip0_r
        ttnn.from_torch = ft_r

        def layers(toks):
            ctx = {}
            h = P.prepare(toks, 0, 0, ctx)
            for li in range(P.cfg.n_layers):
                h = P.layer(li, h, ctx)
            return h

        for T in [int(x) for x in a.lengths.split(",")]:
            toks = base[:T]
            P.prefill(toks, 0, 0)  # compile
            ttnn.synchronize_device(md)
            M.update(mode="rec", ids=[], ups=[])
            t = time.perf_counter()
            layers(toks)
            ttnn.synchronize_device(md)
            t_un = time.perf_counter() - t
            M.update(mode="replay", i=0, u=0)
            t = time.perf_counter()
            layers(toks)
            ttnn.synchronize_device(md)
            t_rep = time.perf_counter() - t
            M.update(i=0, u=0)
            tid = ttnn.begin_trace_capture(md, cq_id=0)
            try:
                layers(toks)
            finally:
                ttnn.end_trace_capture(md, tid, cq_id=0)
            ts = []
            for _ in range(5):
                ttnn.synchronize_device(md)
                t = time.perf_counter()
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                ts.append(time.perf_counter() - t)
            ttnn.release_trace(md, tid)
            print(
                f"[trace] T={T}: layers untraced {t_un * 1e3:.1f} ms (replayed routing/uploads {t_rep * 1e3:.1f} ms); "
                f"traced {min(ts) * 1e3:.1f} ms (all {[round(x * 1e3, 1) for x in ts]}); uploads {len(M['ups'])}",
                flush=True,
            )
    finally:
        ttnn.from_torch = ft
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
