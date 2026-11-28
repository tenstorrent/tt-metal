# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""E1 bake-off: bank-run coalesced B reads (+ the output-write twin) on a COPY of g1_minimal_matmul (./gmm).

Variants (descriptor constants of the copy, kernels/bank_perm.hpp):
  baseline   BANK_PERM_MODE 0                      -- the op today (byte-identical kernels path)
  a_reads    mode 1, B runs coalesced, out per-tile  -- in-block bank permutation, reads only
  a_rw       mode 1, B + output (+ bias) runs        -- in-block, reads + writes
  a_reads_nat mode 1, B runs, output per tile in NATURAL column order (the op's write order, permuted L1 slots)
  *_norot    the same with every row's runs visited from run 0 (GM_PERM_ROT 0: all cores walk the banks in lockstep)
  b_reads    mode 2, B runs, out per-tile            -- bank-major column assignment, reads only
  b_rw       mode 2, B + output (+ bias) runs        -- bank-major, reads + writes

Each test makes exactly ONE op call (so the profiler CSV has one row per test, in order) and gates it on PCC /
relative RMS vs torch on the device-quantized operands. Filters: BR_CASES="0,2" (LOOSE_CASES indices),
BR_VARIANTS="baseline,a_rw". Run under scripts/run_safe_pytest.sh --profile --no-py-zones; read the CSV with
report.py.
"""

import os

import pytest
import ttnn

from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES
from ttnn.operations.g1_minimal_matmul.perf_experiments.b_bank_run_reads.gmm import g1_minimal_matmul as _OP
from ttnn.operations.g1_minimal_matmul.perf_experiments.b_bank_run_reads.gmm import (
    g1_minimal_matmul_program_descriptor as _PD,
)

VARIANTS = {
    "baseline": dict(BANK_PERM_MODE=0),
    "a_reads": dict(BANK_PERM_MODE=1, BANK_PERM_OUT_RUNS=False, BANK_PERM_ROW_RUNS=False),
    "a_rw": dict(BANK_PERM_MODE=1),
    "a_reads_nat": dict(BANK_PERM_MODE=1, BANK_PERM_OUT_RUNS="natural", BANK_PERM_ROW_RUNS=False),
    "a_reads_norot": dict(BANK_PERM_MODE=1, BANK_PERM_OUT_RUNS=False, BANK_PERM_ROW_RUNS=False, BANK_PERM_ROT=False),
    "a_rw_norot": dict(BANK_PERM_MODE=1, BANK_PERM_ROT=False),
    "b_reads": dict(BANK_PERM_MODE=2, BANK_PERM_OUT_RUNS=False, BANK_PERM_ROW_RUNS=False),
    "b_rw": dict(BANK_PERM_MODE=2),
}

_CASES = [int(i) for i in os.environ.get("BR_CASES", "0").split(",") if i.strip()]
_VARS = [v.strip() for v in os.environ.get("BR_VARIANTS", ",".join(VARIANTS)).split(",") if v.strip()]
PARAMS = [(i, v) for i in _CASES for v in _VARS]


def _quant(t, dt):
    import torch  # local: no global torch import under ttnn/

    if dt in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        return ttnn.to_torch(ttnn.from_torch(t.float(), dtype=dt, layout=ttnn.TILE_LAYOUT)).float()
    return t.to(torch.bfloat16 if dt == ttnn.bfloat16 else torch.float32).float()


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


@pytest.mark.parametrize("idx,variant", PARAMS, ids=[f"brc{i:02d}-{v}" for i, v in PARAMS])
def test_bank_runs(device, idx, variant, monkeypatch):
    import torch  # local: no global torch import under ttnn/

    for k, v in VARIANTS[variant].items():
        monkeypatch.setattr(_PD, k, v)
    knobs = os.environ.get("BR_KNOBS", "")  # ablation defines (perf tooling): numerics are garbage, not gated
    monkeypatch.setattr(_PD, "ABLATE_DEFINES", knobs)
    for kv in filter(None, os.environ.get("BR_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        assert hasattr(_PD, k.strip()), k
        monkeypatch.setattr(_PD, k.strip(), eval(v.strip()))
    case = LOOSE_CASES[idx]
    ex = case["extras"]
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    assert len(case["inputs"]) == 2, "segmented A not wired in this bench"
    torch.manual_seed(idx)
    a_t = torch.randn(a_shape)
    b_t = torch.randn(b_shape) / b_shape[-2] ** 0.5
    bias_t = torch.randn(1, b_shape[-1]) if case["bias"] == "bias" else None
    tt = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    a = tt(a_t, case["dtype"])
    b = tt(b_t, case["weight_dtype"])
    bias = tt(bias_t, case["weight_dtype"]) if bias_t is not None else None
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ex["math_fidelity"],
        fp32_dest_acc_en=case["fp32_dest_acc_en"],
        math_approx_mode=bool(ex.get("math_approx_mode", False)),
    )
    kw = {}
    if ex.get("memory_config") == "dram":
        kw["memory_config"] = ttnn.DRAM_MEMORY_CONFIG
    if "output_dtype" in ex:
        kw["dtype"] = ex["output_dtype"]
    assert case["activation"] in ("none", "silu", "gelu")
    act = None
    if case["activation"] != "none":
        act = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU if case["activation"] == "silu" else ttnn.UnaryOpType.GELU)
    if act is not None:
        kw["fused_activation"] = act
    out = _OP(a, b, bias, compute_kernel_config=cfg, **kw)
    ttnn.synchronize_device(device)
    got = ttnn.to_torch(out).float()
    y = _quant(a_t, case["dtype"]) @ _quant(b_t, case["weight_dtype"])
    if bias_t is not None:
        y = y + _quant(bias_t, case["weight_dtype"])
    if case["activation"] == "silu":
        y = torch.nn.functional.silu(y)
    elif case["activation"] == "gelu":
        y = torch.nn.functional.gelu(y)
    pcc = _pcc(got, y)
    rrms = float((got - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt())
    print(f"\nBR_RESULT case={idx} variant={variant} pcc={pcc:.6f} rel_rms={rrms:.5f}")
    assert knobs or pcc >= 0.999, (pcc, rrms)


@pytest.mark.parametrize("idx", _CASES)
def test_plan(device, idx):
    """Prints the plan + the E1 defines (no op call)."""
    import torch  # local: no global torch import under ttnn/

    case = LOOSE_CASES[idx]
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    a = ttnn.from_torch(torch.zeros(a_shape), dtype=case["dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=case["weight_dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    out_shape = list(a_shape[:-1]) + [b_shape[-1]]
    out = ttnn.from_torch(
        torch.zeros(out_shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    geom, grid, blk, _ = _PD.plan([a], b, out, True, device, math_fidelity=case["extras"]["math_fidelity"])
    print(
        f"\nBR_PLAN case={idx} grid={grid}\nblk={blk}\nr1a_split={_PD.r1a_split(geom, grid, blk)} "
        f"mode={_PD.operand_mode(geom, grid, blk)} b_banks={geom.b_banks}"
    )
