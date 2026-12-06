# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""dispatch_path: DEVICE KERNEL DURATION [ns] of the op's program vs the ct_table / common_table kernels (the only
device-side change is where setup() reads (start, num)). In-process profiler; run with DP_WHAT=device_time (run.py
sets the profiler env). Per (case, variant): launch 1 dropped, median of launches 2..12. Lines 'DPD ...'."""

import importlib.util
import os
import statistics
from pathlib import Path

import ttnn

_spec = importlib.util.spec_from_file_location("dp_programs", Path(__file__).parent / "programs.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
KEY = "DEVICE KERNEL DURATION [ns]"
CASES = {
    "L0": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT),
    "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    "big_bf16": ((8, 1, 1024, 1024), ttnn.bfloat16, ttnn.TILE_LAYOUT),
}


def _read(dev):
    ttnn.ReadDeviceProfiler(dev)
    out = []
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for p in programs:
            e = (getattr(p, "program_analyses_results", None) or {}).get(KEY)
            if e is not None:
                out.append(float(e.duration))
    return out


def run(dev):
    import torch

    variants = [v for v in os.environ.get("DP_VARIANTS", "base,ct_table").split(",") if v]
    for case in [c for c in os.environ.get("DP_CASES", "L0,rm_bf16,big_bf16").split(",") if c]:
        shape, dt, lay = CASES[case]
        x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.allocate_tensor_on_device(x.spec, dev)
        progs = {v: P.make(out, v) for v in variants}
        res = {v: [] for v in variants}
        for rep in range(2):
            for v in variants if rep == 0 else variants[::-1]:
                _read(dev)
                for _ in range(12):
                    ttnn.generic_op([out], progs[v].descriptor_for(out))
                    ttnn.synchronize_device(dev)
                ns = _read(dev)
                res[v].extend(ns[1:] if rep == 0 else ns)
        assert not bool((ttnn.to_torch(out) != 0).any())
        for v in variants:
            print(
                f"DPD {case:9s} {v:13s} device_ns median {statistics.median(res[v]):8.0f} n={len(res[v])}", flush=True
            )
