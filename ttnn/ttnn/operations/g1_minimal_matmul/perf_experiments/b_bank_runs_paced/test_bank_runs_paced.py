# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""P2E1 bake-off: bank-run coalesced B reads (+ pacing) on a COPY of g1_minimal_matmul (./gmm, HEAD 78607064a6a).

Variants (descriptor constants of the copy, kernels/bank_perm.hpp):
  baseline     BANK_PERM_MODE 0 -- the op today (same kernels path, the perm code compiled out)
  m1           mode 1: in-block bank-run slot order, B (and bias) one read per run, output per tile in natural order
  m1_slot      mode 1, output per tile in slot (run) order
  m1_norot     mode 1, every K row visits its runs from run 0 (no bank stagger)
  m1_capN      mode 1 + in-flight cap: <= N outstanding read requests before each run read
  m1_wN        mode 1 + R1A_LINE_WINDOW = N (the line stream's issue pacing, rounds a turn is spread over)
  m2           mode 2: bank-major column assignment (1-2 runs of up to 25 tiles per K row)
  m2_rmN       mode 2, runs split into reads of <= N tiles
  m2_capN      mode 2 + cap

Each test makes exactly ONE op call (so the profiler CSV has one op row per test, in order) and gates it on PCC /
relative RMS vs torch on the device-quantized operands (skipped under ablation knobs). Filters: BR_CASES="0,2"
(LOOSE_CASES indices), BR_VARIANTS="baseline,m1"; BR_KNOBS = ablation defines; BR_PD_SET="K=V,.." descriptor overrides.
"""

import ast
import os

import pytest
import ttnn

from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES
from ttnn.operations.g1_minimal_matmul.perf_experiments.b_bank_runs_paced.gmm import g1_minimal_matmul as _OP
from ttnn.operations.g1_minimal_matmul.perf_experiments.b_bank_runs_paced.gmm import (
    g1_minimal_matmul_program_descriptor as _PD,
)


def _variants():
    v = {
        "baseline": dict(BANK_PERM_MODE=0),
        "m1": dict(BANK_PERM_MODE=1),
        "m1_slot": dict(BANK_PERM_MODE=1, BANK_PERM_OUT_ORDER=1),
        "m1_norot": dict(BANK_PERM_MODE=1, BANK_PERM_ROT=False),
        "m2": dict(BANK_PERM_MODE=2),
        "m1_os": dict(BANK_PERM_MODE=1, BANK_PERM_OWNS_NAT=False),
        "m3p2": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=2),
        "m3p3": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=3),
        "m3p1": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=1),
        "m3": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=64),
        "m3r": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=64, BANK_PERM_LROT=True),
        "m3rp2": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=2, BANK_PERM_LROT=True),
        "m3r3": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=64, BANK_PERM_LROT=3),
        "m3r5": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=64, BANK_PERM_LROT=5),
        "m3r2": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=64, BANK_PERM_LROT=2),
        "m3a": dict(BANK_PERM_MODE=3, BANK_PERM_PIECE=64, BANK_PERM_LROT="auto"),
    }
    for n in (1, 2, 3, 4, 6, 8, 16, 32):
        v[f"m1_cap{n}"] = dict(BANK_PERM_MODE=1, BANK_PERM_CAP=n)
        v[f"m2_cap{n}"] = dict(BANK_PERM_MODE=2, BANK_PERM_CAP=n)
        v[f"m2_rm{n}"] = dict(BANK_PERM_MODE=2, BANK_PERM_RUN_MAX=n)
        v[f"m1_w{n}"] = dict(BANK_PERM_MODE=1, R1A_LINE_WINDOW=n)
        v[f"base_w{n}"] = dict(BANK_PERM_MODE=0, R1A_LINE_WINDOW=n)
        v[f"m2_w{n}"] = dict(BANK_PERM_MODE=2, R1A_LINE_WINDOW=n)
    return v


VARIANTS = _variants()

_CASES = [int(i) for i in os.environ.get("BR_CASES", "0").split(",") if i.strip()]
_VARS = [v.strip() for v in os.environ.get("BR_VARIANTS", "baseline,m1").split(",") if v.strip()]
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


def _swiglu_pairs(y):
    import torch

    *lead, n = y.shape
    t = y.reshape(*lead, n // 64, 2, 32)
    return (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*lead, n // 2)


@pytest.mark.parametrize("idx,variant", PARAMS, ids=[f"brc{i:02d}-{v}" for i, v in PARAMS])
def test_bank_runs_paced(device, idx, variant, monkeypatch):
    import torch  # local: no global torch import under ttnn/

    for k, v in VARIANTS[variant].items():
        assert hasattr(_PD, k), k
        monkeypatch.setattr(_PD, k, v)
    knobs = os.environ.get("BR_KNOBS", "")  # ablation defines (perf tooling): numerics are garbage, not gated
    monkeypatch.setattr(_PD, "ABLATE_DEFINES", knobs)
    for kv in filter(None, os.environ.get("BR_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        assert hasattr(_PD, k.strip()), k
        monkeypatch.setattr(_PD, k.strip(), ast.literal_eval(v.strip()))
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
    act = None
    if case["activation"] in ("silu", "gelu"):
        act = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU if case["activation"] == "silu" else ttnn.UnaryOpType.GELU)
        kw["fused_activation"] = act
    if case["activation"] == "swiglu":
        kw["fuse_swiglu"] = True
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
    elif case["activation"] == "swiglu":
        y = _swiglu_pairs(y)
    got = got.reshape(y.shape)
    pcc = _pcc(got, y)
    rrms = float((got - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt())
    print(f"\nBR_RESULT case={idx} variant={variant} pcc={pcc:.6f} rel_rms={rrms:.5f}")
    assert knobs or (pcc >= 0.9998 and rrms <= 0.02), (pcc, rrms)


@pytest.mark.parametrize("idx", _CASES)
def test_plan(device, idx, monkeypatch):
    """Prints the plan + the P2E1 defines for mode 1 / 2 (no op call)."""
    import torch  # local: no global torch import under ttnn/

    case = LOOSE_CASES[idx]
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    a = ttnn.from_torch(torch.zeros(a_shape), dtype=case["dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=case["weight_dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    n_out = b_shape[-1] // 2 if case["activation"] == "swiglu" else b_shape[-1]
    out_shape = list(a_shape[:-1]) + [n_out]
    out = ttnn.from_torch(
        torch.zeros(out_shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    geom, grid, blk, _ = _PD.plan(
        a,
        b,
        out,
        bool(case["fp32_dest_acc_en"]),
        device,
        math_fidelity=case["extras"]["math_fidelity"],
        epilogue="swiglu" if case["activation"] == "swiglu" else "none",
    )
    defs = {}
    monkeypatch.setattr(_PD, "BANK_PERM_LROT", "auto")
    for m in (3,):
        monkeypatch.setattr(_PD, "BANK_PERM_MODE", m)
        defs[m] = _PD.bank_perm_defines(geom, grid, blk, b, out, None, None)
    if defs[3]:
        nb = int(dict(defs[3])["GM_PERM_NB"])
        defs["cost"] = {m: round(_PD.perm_drain_cost(geom, grid, blk, nb, m), 2) for m in (0, 1, 3, 5, 7)}
    print(f"\nBR_PLAN case={idx} grid={grid}\nblk={blk}\nmode={_PD.operand_mode(geom, grid, blk)} perm={defs}")


def _run_variant(device, case, a, b, bias, variant, monkeypatch):
    for k, v in VARIANTS[variant].items():
        monkeypatch.setattr(_PD, k, v)
    ex = case["extras"]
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
    out = _OP(a, b, bias, compute_kernel_config=cfg, **kw)
    return ttnn.to_torch(out)


@pytest.mark.parametrize("idx", _CASES)
def test_bitexact(device, idx, monkeypatch):
    """BR_BITEXACT_VARIANT (default m3a) output is bit-identical to the baseline's (same inputs)."""
    import torch

    case = LOOSE_CASES[idx]
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    torch.manual_seed(idx)
    tt = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    a = tt(torch.randn(a_shape), case["dtype"])
    b = tt(torch.randn(b_shape) / b_shape[-2] ** 0.5, case["weight_dtype"])
    bias = tt(torch.randn(1, b_shape[-1]), case["weight_dtype"]) if case["bias"] == "bias" else None
    base = _run_variant(device, case, a, b, bias, "baseline", monkeypatch)
    var = os.environ.get("BR_BITEXACT_VARIANT", "m3a")
    cand = _run_variant(device, case, a, b, bias, var, monkeypatch)
    print(f"\nBR_BITEXACT case={idx} variant={var} equal={torch.equal(base, cand)}")
    assert torch.equal(base, cand)
