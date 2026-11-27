# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Whole-op check of the last_kblock_finalize candidate on a FORK of g1_linear (g1_linear_fork/, untouched real op).

FORK_RELOAD=1 (default): every bias-free multi-K-block raw-expressible walk runs kw::matmul_reload_out.
FORK_RELOAD=0: the fork is the real op (baseline). One pytest process per mode (program-cache safety):

    FORK_RELOAD=0 scripts/run_safe_pytest.sh --run-all <this file> --import-mode=prepend
    FORK_RELOAD=1 scripts/run_safe_pytest.sh --run-all <this file> --import-mode=prepend

Cases = tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_r3_bench.py::test_prefill128 (bf16 x bfp4, LoFi,
fp32 DEST) + activations on the focus. Metric: DEVICE KERNEL DURATION [ns] (in-process profiler, median of 3).
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

import math
import statistics
import sys

import pytest
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g1_linear_fork import g1_linear  # noqa: E402

BF16, BFP4 = ttnn.bfloat16, ttnn.bfloat4_b
_KEY = "DEVICE KERNEL DURATION [ns]"


def _read_ns(device):
    ttnn.ReadDeviceProfiler(device)
    total, found = 0.0, False
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for program in programs:
            entry = (getattr(program, "program_analyses_results", None) or {}).get(_KEY)
            if entry is not None:
                total += float(entry.duration)
                found = True
    return total if found else None


@pytest.mark.parametrize(
    "m,k,n,a_l1,act",
    [
        pytest.param(128, 5120, 8704, True, None, id="gate_up_l1"),  # PERF FOCUS 1
        pytest.param(128, 5120, 8704, True, "relu", id="gate_up_l1_relu"),
        pytest.param(128, 5120, 8704, True, "silu", id="gate_up_l1_silu"),
        pytest.param(128, 5120, 4160, True, None, id="in_proj_l1"),
        pytest.param(128, 1536, 5120, True, None, id="out_proj_l1"),
        pytest.param(128, 4352, 5120, True, None, id="down_l1"),
        pytest.param(128, 5120, 3584, False, None, id="qkvg_dram"),
        pytest.param(128, 5120, 8704, False, None, id="gate_up_dram"),
        pytest.param(128, 1536, 5120, False, None, id="o_proj_dram"),
        pytest.param(128, 4352, 5120, False, None, id="down_dram"),
    ],
)
def test_fork(device, m, k, n, a_l1, act):
    import torch  # local: no global torch import under ttnn/

    torch.manual_seed(0)
    A = torch.randn(1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.from_torch(
        A,
        dtype=BF16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG if a_l1 else ttnn.DRAM_MEMORY_CONFIG,
    )
    b = ttnn.from_torch(B, dtype=BFP4, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )
    _read_ns(device)
    samples, out = [], None
    for _ in range(3):
        out = g1_linear(a, b, dtype=BF16, activation=act, compute_kernel_config=cfg)
        ttnn.synchronize_device(device)
        samples.append(_read_ns(device))
    ref = A.float() @ ttnn.to_torch(b).float()
    if act == "relu":
        ref = torch.relu(ref)
    elif act == "silu":
        ref = torch.nn.functional.silu(ref)
    got = ttnn.to_torch(out).float()
    g, r = got.flatten().double(), ref.flatten().double()
    pcc = torch.corrcoef(torch.stack([g, r]))[0, 1].item()
    rms = ((g - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()
    mode = os.environ.get("FORK_RELOAD", "1")
    tag = f"{m}x{k}x{n}_{'l1' if a_l1 else 'dram'}_{act or 'none'}"
    dump = os.environ.get("FORK_DUMP", "/tmp/last_kblock_finalize_fork_outputs")  # bit-identity across modes
    os.makedirs(dump, exist_ok=True)
    torch.save(got.to(torch.bfloat16), os.path.join(dump, f"{tag}_reload{mode}.pt"))
    print(
        f"\nFORK reload={mode} {tag}: ns={statistics.median(samples):.0f} samples={[int(s) for s in samples]} "
        f"pcc={pcc:.6f} rel_rms={rms:.5f}"
    )
    assert pcc >= 0.9995 and rms <= 0.02


# R4 (dram_sharded decode) family -- tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_r4_bench.py::test_decode.
# PERF FOCUS 2 (down) runs the streamed raw walk today (DS_NONE_RAW_WALK, tail-bound, GM_K_TAIL pieces).
@pytest.mark.parametrize(
    "m,k,n,cores,granule",
    [
        pytest.param(1, 4352, 5120, 8, 32, id="r4_down"),  # PERF FOCUS 2
        pytest.param(32, 4352, 5120, 8, 32, id="r4_down_b32"),
        pytest.param(1, 5120, 9216, (10, 4), 32, id="r4_gate_up"),
        pytest.param(1, 5120, 16384, 8, 64, id="r4_lm_head"),
    ],
)
def test_fork_r4(device, m, k, n, cores, granule):
    import torch  # local: no global torch import under ttnn/

    ml = ttnn.TensorMemoryLayout
    grid = device.compute_with_storage_grid_size()
    if isinstance(cores, tuple):
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores[0] - 1, cores[1] - 1))})
        ncores = cores[0] * cores[1]
    else:
        crs = ttnn.num_cores_to_corerangeset(cores, grid, True)
        ncores = cores
    a_mc = ttnn.MemoryConfig(
        ml.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs, [32 * -(-m // 32), k // ncores], ttnn.ShardOrientation.ROW_MAJOR),
    )
    banks = device.dram_grid_size().x
    width = -(-n // (granule * banks)) * granule
    bgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    b_mc = ttnn.MemoryConfig(
        ml.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(bgrid, [k, width], ttnn.ShardOrientation.ROW_MAJOR)
    )
    torch.manual_seed(0)
    A = torch.randn(1, 1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.to_memory_config(ttnn.from_torch(A, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device), a_mc)
    b = ttnn.to_memory_config(ttnn.from_torch(B, dtype=BFP4, layout=ttnn.TILE_LAYOUT, device=device), b_mc)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )
    _read_ns(device)
    samples, out = [], None
    for _ in range(3):
        out = g1_linear(a, b, dtype=BF16, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, compute_kernel_config=cfg)
        ttnn.synchronize_device(device)
        samples.append(_read_ns(device))
    ref = A.float() @ ttnn.to_torch(b).float()
    got = ttnn.to_torch(out).float()[..., :n]
    g, r = got.flatten().double(), ref.flatten().double()
    pcc = torch.corrcoef(torch.stack([g, r]))[0, 1].item()
    rms = ((g - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()
    mode = os.environ.get("FORK_RELOAD", "1")
    tag = f"r4_{m}x{k}x{n}"
    dump = os.environ.get("FORK_DUMP", "/tmp/last_kblock_finalize_fork_outputs")
    os.makedirs(dump, exist_ok=True)
    torch.save(got.to(torch.bfloat16), os.path.join(dump, f"{tag}_reload{mode}.pt"))
    print(
        f"\nFORK reload={mode} {tag}: ns={statistics.median(samples):.0f} samples={[int(s) for s in samples]} "
        f"pcc={pcc:.6f} rel_rms={rms:.5f}"
    )
    assert pcc >= 0.9995 and rms <= 0.02
