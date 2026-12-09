# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Refinement 6 A/B: every production case of the golden suite (feature_spec.INPUTS), gen_typecast vs stock ttnn.typecast.

    scripts/run_safe_pytest.sh -s tests/ttnn/unit_tests/operations/gen_typecast/bench_r6_ab.py::test_bench     (device profiler read in-process; no Tracy build needed)

Each case and side: CALLS launches (the first is the program-cache miss); median DEVICE KERNEL DURATION of launches 2..CALLS.
Prints a markdown table and the count of cases slower than stock.
"""
import importlib
import os
import statistics

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

import torch
import ttnn

CALLS = 5
_DURATION_KEY = "DEVICE KERNEL DURATION [ns]"


def _read_ns(device):
    ttnn.ReadDeviceProfiler(device)
    vals = []
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for p in programs:
            e = (getattr(p, "program_analyses_results", None) or {}).get(_DURATION_KEY)
            if e is not None:
                vals.append(float(e.duration))
    return vals


def _measure(device, fn, t, dtype):
    _read_ns(device)  # drain
    for _ in range(CALLS):
        y = fn(t, dtype)
        ttnn.synchronize_device(device)
        ttnn.deallocate(y)
    vals = _read_ns(device)
    return statistics.median(vals[1:]) if len(vals) > 1 else float("nan")


def test_bench(device):
    spec = importlib.import_module("eval.golden_tests.gen_typecast.feature_spec")
    from ttnn.operations.gen_typecast import gen_typecast

    rows, slower = [], 0
    only = set(filter(None, os.environ.get("BENCH_CASES", "").split(",")))
    for (sc,) in spec.INPUTS:
        if only and sc["case"] not in only:
            continue
        shape, dt = sc["input_shape"], sc["dtype"]
        torch.manual_seed(7)
        if dt == ttnn.uint32:
            x = torch.randint(0, 2**31 - 1, shape, dtype=torch.int64)
        elif dt in (ttnn.int32, ttnn.uint16):
            x = torch.randint(0, 30000, shape, dtype=torch.int32)
        else:
            x = torch.randn(shape) * 50
        mem = ttnn.L1_MEMORY_CONFIG if sc["buffer"] == "l1" else ttnn.DRAM_MEMORY_CONFIG
        t = ttnn.from_torch(x, dtype=dt, layout=sc["layout"], device=device, memory_config=mem)
        ours = _measure(device, gen_typecast, t, sc["output_dtype"])
        stock = _measure(device, ttnn.typecast, t, sc["output_dtype"])
        ttnn.deallocate(t)
        r = stock / ours
        slower += r < 1
        tag = " LOSS" if r < 0.98 else (" tie" if r < 1.02 else "")
        rows.append(f"| {sc['case']} | {ours:.0f} | {stock:.0f} | {r:.2f}{tag} |")
    print("BENCH_TABLE_BEGIN")
    print("| case | g6 ns | stock ns | stock/g6 |\n|---|---|---|---|")
    print("\n".join(rows))
    print(f"cases slower than stock: {slower} of {len(rows)}")
    print("BENCH_TABLE_END")
