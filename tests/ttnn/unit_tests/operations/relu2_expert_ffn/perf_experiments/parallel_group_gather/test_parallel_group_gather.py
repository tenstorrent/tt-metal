# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""relu2_expert_ffn perf experiment: parallel in-group a gather vs 8 rotating Mcast rounds.

scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/relu2_expert_ffn/perf_experiments/parallel_group_gather/test_parallel_group_gather.py
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import ttnn

_ROOT = Path(__file__).resolve().parents[7]
_EXP = _ROOT / "ttnn/ttnn/operations/relu2_expert_ffn/perf_experiments/parallel_group_gather"
_spec = importlib.util.spec_from_file_location("pgg_bench", _EXP / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

ORDER = tuple(os.environ.get("PGG_VARIANTS", "baseline,par_ucast,par_mcast,par_mcast_ui,seq_token").split(","))
CASES = [tuple(int(v) for v in c.split("x")) for c in os.environ.get("PGG_CASES", "8x1,8x40,4x40,16x40").split(",")]
RESULTS = _EXP / "results.jsonl"


def _out(device):
    t = torch.zeros((128, 16), dtype=torch.int32)
    return ttnn.from_torch(
        t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _check(out):
    o = ttnn.to_torch(out).to(torch.int64) & 0xFFFFFFFF
    rows = o[:112]
    errs = int(rows[:, 0].sum())
    checked = int(rows[:, 1].sum())
    bad = rows[rows[:, 0] != 0][:3].tolist()
    return errs, checked, bad


def _kernel_ns(device):
    ttnn.ReadDeviceProfiler(device)
    data = ttnn.get_latest_programs_perf_data()
    tot = None
    for progs in (data or {}).values():
        for p in progs:
            e = (getattr(p, "program_analyses_results", None) or {}).get("DEVICE KERNEL DURATION [ns]")
            if e is not None:
                tot = (tot or 0) + float(e.duration)
    return tot


@pytest.mark.parametrize("variant", ORDER)
def test_correct(device, variant):
    out = _out(device)
    bench.run(device, out, variant, n_chunks=40, slice_tiles=8, full_check=True)
    errs, checked, bad = _check(out)
    print(f"CORRECT {variant}: errors={errs} checked_words={checked} bad={bad}")
    assert checked == 112 * 40 * 8 * (8 * 1088 // 4)
    assert errs == 0, bad


@pytest.mark.parametrize("slice_tiles,n_chunks", CASES)
@pytest.mark.parametrize("variant", ORDER)
def test_perf(device, variant, slice_tiles, n_chunks):
    out = _out(device)
    bench.run(device, out, variant, n_chunks, slice_tiles, False)  # compile + first run
    ttnn.synchronize_device(device)
    _kernel_ns(device)
    samples = []
    for _ in range(3):
        bench.run(device, out, variant, n_chunks, slice_tiles, False)
        ttnn.synchronize_device(device)
        samples.append(_kernel_ns(device))
    errs, checked, bad = _check(out)
    med = sorted(samples)[1]
    print(f"PERF {variant} slice={slice_tiles} chunks={n_chunks}: ns={samples} median={med} errors={errs}")
    with open(RESULTS, "a") as f:
        f.write(
            json.dumps(
                dict(
                    variant=variant,
                    slice_tiles=slice_tiles,
                    n_chunks=n_chunks,
                    ns=samples,
                    median=med,
                    errors=errs,
                    checked=checked,
                )
            )
            + "\n"
        )
    assert errs == 0, bad
