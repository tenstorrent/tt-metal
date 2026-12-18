#!/usr/bin/env python3
"""Prefill wall time per length (full model, last-token logits), then a per-part breakdown (synchronizing timers).
Run through tools/devjob.sh.   python tests/time_prefill.py [--lengths 128,2048,4096] [--breakdown 4096]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, HERE)

from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from weights import Qwen4Weights, dram_used_per_chip  # noqa: E402

import ttnn  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="128,2048,4096")
    ap.add_argument("--breakdown", default="4096")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sweep", default="", help="ENV=v1,v2,... : time each length under each value")
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",") if x]
    bds = [int(x) for x in a.breakdown.split(",") if x]
    maxlen = max(lengths + bds)
    base = torch.load(GOLD)["tokens"].tolist()
    toks = (base * (maxlen // len(base) + 1))[:maxlen]

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    res = {}
    try:
        t0 = time.time()
        W = Qwen4Weights(mesh)
        W.load_all()
        res["load_s"] = time.time() - t0
        mb = -(-maxlen // 64)
        st = Qwen4State(mesh, W.cfg, num_blocks=mb + 8, max_blocks_per_user=mb)
        st.page_table[0] = np.arange(mb)
        P = Qwen4Prefill(mesh, W, st, max_chunk=4096)
        used, tot = dram_used_per_chip(mesh)
        res["dram_gib_per_chip"] = used / 2**30
        print(f"[setup] load {res['load_s']:.1f}s DRAM/chip {used / 2**30:.2f}/{tot / 2**30:.2f} GiB", flush=True)
        sweep = [None]
        if a.sweep:
            ek, ev = a.sweep.split("=")
            sweep = [(ek, v) for v in ev.split(",")]
        for sw in sweep:
            if sw:
                os.environ[sw[0]] = sw[1]
                print(f"[sweep] {sw[0]}={sw[1]}", flush=True)
            for L in lengths:
                ts = []
                for r in range(a.reps + 1):  # first rep compiles
                    ttnn.synchronize_device(mesh)
                    t = time.perf_counter()
                    lg = P.prefill(toks[:L], 0, 0)
                    ttnn.synchronize_device(mesh)
                    ts.append(time.perf_counter() - t)
                res[f"T{L}" + (f"_{sw[0]}={sw[1]}" if sw else "")] = {"first_s": ts[0], "s": min(ts[1:]), "all": ts}
                print(
                    f"[time] T={L}: {min(ts[1:]):.3f} s (first {ts[0]:.2f} s) top1 id {int(lg.reshape(-1).argmax())}",
                    flush=True,
                )
        for L in bds:
            P.T.enabled = True
            P.T.t.clear()
            P.T.n.clear()
            t = time.perf_counter()
            P.prefill(toks[:L], 0, 0)
            P.T.stop()
            tot_s = time.perf_counter() - t
            P.T.enabled = False
            parts = dict(sorted(P.T.t.items(), key=lambda kv: -kv[1]))
            res[f"breakdown{L}"] = {"total_s": tot_s, "parts": parts}
            print(f"[breakdown] T={L} total {tot_s:.3f} s (synchronized)", flush=True)
            for k, v in parts.items():
                print(f"    {k:22s} {v * 1e3:9.1f} ms  ({P.T.n[k]} calls)", flush=True)
    finally:
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
