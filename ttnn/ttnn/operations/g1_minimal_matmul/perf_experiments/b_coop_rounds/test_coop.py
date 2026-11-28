# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""P2E3 bake-off: cooperative B line rounds on a COPY of g1_minimal_matmul (./gmm, kernels/coop_stream.hpp).

Variants = descriptor constants of the copy (COOP_C 0 is the op's line stream, byte-identical kernel path):
  baseline   COOP_C 0
  cK         every round split over K line cores (tile-granular slices), reads up to COOP_LEAD (1) rounds ahead
  cK_l0      ... reads issued at the round's own start only
  cK_row     ... slice boundaries on K rows
  cK_head    the first 5 deliveries of each block (4 ramp heads + the ragged one under the chunked finish) split K
             ways (slices issued up to 1 round ahead), the rest one injector with the line stream's WINDOW pacing
  cK_head_l0 ... slices issued at their own round only;  cK_hN: the first N deliveries split (LEAD 0)
  cK_s1      one slice slot, LEAD 1: a core's next slice goes out right after its own send (not before)
  c1         every round one injector, window-paced (the line stream re-expressed on the coop protocol: sanity)

Each test makes exactly ONE op call (the profiler CSV has one row per test, in order) and gates it on PCC / relative
RMS vs torch on the device-quantized operands. Filters: CO_CASES="0,2", CO_VARIANTS="baseline,c8".
"""

import os

import pytest
import ttnn

from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES
from ttnn.operations.g1_minimal_matmul.perf_experiments.b_coop_rounds.gmm import g1_minimal_matmul as _OP
from ttnn.operations.g1_minimal_matmul.perf_experiments.b_coop_rounds.gmm import (
    g1_minimal_matmul_program_descriptor as _PD,
)

VARIANTS = {"baseline": dict(COOP_C=0), "c1": dict(COOP_C=1)}
for _c in (2, 4, 8):
    VARIANTS[f"c{_c}"] = dict(COOP_C=_c)
    VARIANTS[f"c{_c}_l0"] = dict(COOP_C=_c, COOP_LEAD=0)
    VARIANTS[f"c{_c}_l2"] = dict(COOP_C=_c, COOP_LEAD=2)
    VARIANTS[f"c{_c}_row"] = dict(COOP_C=_c, COOP_ROW=True)
    VARIANTS[f"c{_c}_head"] = dict(COOP_C=_c, COOP_HEAD=5, COOP_BODY=1)
    VARIANTS[f"c{_c}_head_l0"] = dict(COOP_C=_c, COOP_HEAD=5, COOP_BODY=1, COOP_LEAD=0)
    VARIANTS[f"c{_c}_h4"] = dict(COOP_C=_c, COOP_HEAD=4, COOP_BODY=1, COOP_LEAD=0)
    VARIANTS[f"c{_c}_h3"] = dict(COOP_C=_c, COOP_HEAD=3, COOP_BODY=1, COOP_LEAD=0)
    VARIANTS[f"c{_c}_h2"] = dict(COOP_C=_c, COOP_HEAD=2, COOP_BODY=1, COOP_LEAD=0)
    VARIANTS[f"c{_c}_h1"] = dict(COOP_C=_c, COOP_HEAD=1, COOP_BODY=1, COOP_LEAD=0)
    VARIANTS[f"c{_c}_s1"] = dict(COOP_C=_c, COOP_LEAD=1, COOP_SLOTS=1)
    VARIANTS[f"c{_c}_s1_l2"] = dict(COOP_C=_c, COOP_LEAD=2, COOP_SLOTS=1)

_CASES = [int(i) for i in os.environ.get("CO_CASES", "0").split(",") if i.strip()]
_VARS = [v.strip() for v in os.environ.get("CO_VARIANTS", "baseline,c8").split(",") if v.strip()]
PARAMS = [(i, v) for i in _CASES for v in _VARS]


def _quant(t, dt):
    import torch

    if dt in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        return ttnn.to_torch(ttnn.from_torch(t.float(), dtype=dt, layout=ttnn.TILE_LAYOUT)).float()
    return t.to(torch.bfloat16 if dt == ttnn.bfloat16 else torch.float32).float()


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def _setup(monkeypatch, variant):
    for k, v in VARIANTS[variant].items():
        monkeypatch.setattr(_PD, k, v)
    knobs = os.environ.get("CO_KNOBS", "")  # ablation defines (perf tooling): numerics garbage, not gated
    monkeypatch.setattr(_PD, "ABLATE_DEFINES", knobs)
    for kv in filter(None, os.environ.get("CO_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        assert hasattr(_PD, k.strip()), k
        monkeypatch.setattr(_PD, k.strip(), eval(v.strip()))
    return knobs


@pytest.mark.parametrize("idx,variant", PARAMS, ids=[f"coc{i:02d}-{v}" for i, v in PARAMS])
def test_coop(device, idx, variant, monkeypatch):
    import torch

    knobs = _setup(monkeypatch, variant)
    case = LOOSE_CASES[idx]
    ex = case["extras"]
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    torch.manual_seed(idx)
    tt = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    if len(case["inputs"]) > 2:
        kp, ks = case["inputs"][2]
        a_p, a_s = torch.randn(*a_shape[:-1], kp), torch.randn(*a_shape[:-1], ks)
        a_t = torch.cat([a_p, a_s], -1)
        a = [tt(a_p, case["dtype"]), tt(a_s, case["dtype"])]
    else:
        a_t = torch.randn(a_shape)
        a = tt(a_t, case["dtype"])
    b_t = torch.randn(b_shape) / b_shape[-2] ** 0.5
    bias_t = torch.randn(1, b_shape[-1]) if case["bias"] == "bias" else None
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
    swiglu = case["activation"] == "swiglu"
    monkeypatch.setattr(_PD, "LAST_COOP", "n/a")
    out = _OP(a, b, bias, compute_kernel_config=cfg, fuse_swiglu=swiglu, **kw)
    ttnn.synchronize_device(device)
    got = ttnn.to_torch(out).float()
    y = _quant(a_t, case["dtype"]) @ _quant(b_t, case["weight_dtype"])
    if bias_t is not None:
        y = y + _quant(bias_t, case["weight_dtype"])
    if swiglu:
        g, u = y[..., 0::2], y[..., 1::2]
        y = torch.nn.functional.silu(g) * u
    pcc = _pcc(got, y)
    rrms = float((got - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt())
    print(f"\nCO_RESULT case={idx} variant={variant} pcc={pcc:.6f} rel_rms={rrms:.5f} path={_PD.LAST_COOP}")
    assert knobs or pcc >= 0.999, (pcc, rrms)


@pytest.mark.parametrize("idx", _CASES)
def test_plan(device, idx):
    """Prints the plan (no op call): split lines? grid, blocking, coop expressibility."""
    import torch

    case = LOOSE_CASES[idx]
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    a = ttnn.from_torch(torch.zeros(a_shape), dtype=case["dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=case["weight_dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    out_shape = list(a_shape[:-1]) + [b_shape[-1] // (2 if case["activation"] == "swiglu" else 1)]
    out = ttnn.from_torch(
        torch.zeros(out_shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ep = "swiglu" if case["activation"] == "swiglu" else "none"
    geom, grid, blk, (gx, gy) = _PD.plan(
        [a], b, out, True, device, epilogue=ep, math_fidelity=case["extras"]["math_fidelity"]
    )
    split = grid.placement != "zones" and _PD.r1a_split(geom, grid, blk)
    print(
        f"\nCO_PLAN case={idx} split={split} placement={grid.placement} grid={grid.grid_m}x{grid.grid_n} "
        f"mode={_PD.operand_mode(geom, grid, blk) if grid.placement != 'zones' else 'zones'} "
        f"blk=m{blk.block_m_tiles} n{blk.block_n_tiles} k{blk.block_k_tiles} nkb{blk.num_k_blocks}"
    )
