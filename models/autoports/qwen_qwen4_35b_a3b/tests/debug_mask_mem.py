#!/usr/bin/env python3
"""Sparse-mask build (Qwen4Prefill._mask_from_keys) at long contexts: the row-sliced build (MASK_SLICE_BYTES) vs
the whole-height build, bit-identical, and the peak DRAM of each at Sq x Lv (DRAM allocated after the build minus
before, and the largest growth seen between ops: the builds run op by op with a synchronize after each slice).
Random indexer queries / keys; no weights are loaded (config only).
Run through tools/devjob.sh: python -u tests/debug_mask_mem.py [--cases 4096x32768,4096x131072,2560x131072]"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

import prefill as pf  # noqa: E402
from prefill import MASK_MAX_SLICES, Qwen4Prefill  # noqa: E402
from prefill_pagecopy import PrefillDynCopy  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights, dram_used_per_chip  # noqa: E402

import ttnn  # noqa: E402

PEAK = [0]
OPS = (
    "ge",
    "repeat_interleave",
    "typecast",
    "logical_or",
    "rsub",
    "multiply",
    "slice",
    "empty",
    "topk",
    "min",
    "to_layout",
)


def track(md):
    """Wrap the ttnn ops of the mask build: record the DRAM allocated after each (host-side allocator: exact)."""
    for nm in OPS:
        f = getattr(ttnn, nm)

        def w(*args, _f=f, **kw):
            r = _f(*args, **kw)
            PEAK[0] = max(PEAK[0], dram_used_per_chip(md)[0])
            return r

        setattr(ttnn, nm, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="4096x32768,2560x131072,4096x131072")
    ap.add_argument("--whole-max", type=int, default=32768, help="largest Lv also built whole for the bit check")
    a = ap.parse_args()
    md = open_q4_mesh()
    ok = True
    try:
        cfg = Qwen4Weights(md).cfg
        P = Qwen4Prefill.__new__(Qwen4Prefill)
        P.mesh, P.cfg, P.rep = md, cfg, ttnn.ReplicateTensorToMesh(md)
        P._consts, P._fresh, P._tin = {}, False, None
        P.dc = PrefillDynCopy(md)
        P._slice_off = [P.dc.offset_tensor(i) for i in range(MASK_MAX_SLICES)]
        track(md)
        used0, total = dram_used_per_chip(md)
        print(f"[mem] DRAM per chip: {used0 / 2**30:.2f} GiB allocated of {total / 2**30:.2f}", flush=True)
        host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
        for cs in a.cases.split(","):
            Sq, Lv = (int(x) for x in cs.split("x"))
            a0 = Lv // 2 + 1024  # a mid-context chunk of the Lv bucket: every query sees past groups
            torch.manual_seed(0)
            iq = P.up(torch.randn(1, cfg.idx_heads, Sq, cfg.idx_dim), pf.FP32)
            allc = P.up(torch.randn(1, 1, Lv // cfg.idx_ratio, cfg.idx_dim), pf.BF16, pf.RM)
            res = {}
            for mode in ("sliced", "whole"):
                if mode == "whole" and Lv > a.whole_max:
                    continue
                saved = pf.MASK_SLICE_BYTES
                if mode == "whole":
                    pf.MASK_SLICE_BYTES = 1 << 40
                ttnn.synchronize_device(md)
                u0, _ = dram_used_per_chip(md)
                PEAK[0] = u0
                rows = P.mask_rows(Sq, Lv)
                m = P._mask_from_keys(iq, allc, a0, Sq, Lv, {})
                ttnn.synchronize_device(md)
                u1, _ = dram_used_per_chip(md)
                pf.MASK_SLICE_BYTES = saved
                res[mode] = host(m)
                print(
                    f"[mem] {mode} Sq={Sq} Lv={Lv}: rows {rows}, mask {m.shape} {m.dtype}, live after build "
                    f"{(u1 - u0) / 2**20:.0f} MiB, peak during build +{(PEAK[0] - u0) / 2**20:.0f} MiB "
                    f"(mask {Sq * Lv * 2 / 2**20:.0f} MiB)",
                    flush=True,
                )
                m.deallocate(True)
            n_sel = int((res["sliced"] == 0).sum())
            print(f"[mem] Sq={Sq} Lv={Lv}: allowed entries {n_sel} of {Sq * Lv}", flush=True)
            if "whole" in res:
                same = torch.equal(res["sliced"], res["whole"])
                ok &= same
                print(f"[mem] Sq={Sq} Lv={Lv}: sliced == whole (bitwise): {same}", flush=True)
            iq.deallocate(True)
            allc.deallocate(True)
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[error] {type(e).__name__}: {e}", flush=True)
    finally:
        ttnn.close_mesh_device(md)
    print("PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
