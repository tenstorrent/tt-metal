# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""E3 ragged_subblock_88core domain sweep over feature_spec LOOSE_CASES on the op COPY (./g1mm_copy).

test_plan_diff: the copy's planner (plan()) with RAGGED_SUBBLOCK = 0 and = 2 for every LOOSE case; prints both plans
  (RG_DIFF when they differ). No op dispatch.
test_loose_run: one op call per selected case (RG_LOOSE_ONLY="0,3") at the case's own config, with the copy's
  constants from G1MM_PD_SET (e.g. RAGGED_SUBBLOCK=2); RG_CHECK=1 checks PCC >= 0.999 against the torch matmul of
  the device-rounded operands (swiglu: helpers.swiglu_pairs).
Run under scripts/run_safe_pytest.sh --profile --no-py-zones for DEVICE KERNEL DURATION.
"""

import ast
import os
import sys

import pytest
import ttnn

from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES
from ttnn.operations.g1_minimal_matmul.perf_experiments.ragged_subblock_88core.g1mm_copy import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.perf_experiments.ragged_subblock_88core.g1mm_copy.g1_minimal_matmul_program_descriptor  # noqa: F401,E501

_PD = sys.modules[
    "ttnn.operations.g1_minimal_matmul.perf_experiments.ragged_subblock_88core.g1mm_copy.g1_minimal_matmul_program_descriptor"
]
_ONLY = {int(i) for i in os.environ.get("RG_LOOSE_ONLY", "").split(",") if i.strip()}


def _id(i, c):
    return f"{i:02d}_A{'x'.join(map(str, c['inputs'][0]))}_B{'x'.join(map(str, c['inputs'][1]))}_{c['activation']}_{c['bias']}"


def _tensors(device, case):
    import torch  # local: no global torch import under ttnn/

    torch.manual_seed(0)
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    tt = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    if len(case["inputs"]) > 2:
        kp, ks = case["inputs"][2]
        ta = [torch.randn(*a_shape[:-1], kp), torch.randn(*a_shape[:-1], ks)]
        a = [tt(x, case["dtype"]) for x in ta]
    else:
        ta = torch.randn(a_shape)
        a = tt(ta, case["dtype"])
    tb = torch.randn(b_shape) / b_shape[-2] ** 0.5
    b = tt(tb, case["weight_dtype"])
    bias = tt(torch.randn(1, b_shape[-1]), case["weight_dtype"]) if case["bias"] == "bias" else None
    return ta, a, b, bias


def _cfg(case):
    ex = case["extras"]
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ex["math_fidelity"],
        fp32_dest_acc_en=case["fp32_dest_acc_en"],
        math_approx_mode=bool(ex.get("math_approx_mode", False)),
    )


def _fmt(grid, blk):
    return (
        f"{grid.grid_m}x{grid.grid_n} {grid.core_m_tiles}x{grid.core_n_tiles} q{grid.q_n} {grid.placement} | blk "
        f"{blk.block_m_tiles}x{blk.block_n_tiles} sb {blk.sb_h}x{blk.sb_w} bk {blk.block_k_tiles}x{blk.num_k_blocks}"
        f" r1g={blk.r1g} wres={blk.weight_resident}"
    )


def test_plan_diff(device, monkeypatch):
    for i, case in enumerate(LOOSE_CASES):
        if _ONLY and i not in _ONLY:
            continue
        ta, a, b, bias = _tensors(device, case)
        a0 = a[0] if isinstance(a, list) else a
        swiglu = case["activation"] == "swiglu"
        n = list(b.shape)[-1]
        ex = case["extras"]
        out_dtype = ex.get("output_dtype", a0.dtype)
        out_mc = ttnn.DRAM_MEMORY_CONFIG if ex.get("memory_config") == "dram" else a0.memory_config()
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(a0.shape)[:-1] + [n // 2 if swiglu else n]), out_dtype, ttnn.TILE_LAYOUT, device, out_mc
        )
        epi = _PD.make_epilogue(bias is not None, case["activation"])
        plans = []
        for mode in (0, 2):
            monkeypatch.setattr(_PD, "RAGGED_SUBBLOCK", mode)
            geom, grid, blk, _ = _PD.plan(a, b, out, case["fp32_dest_acc_en"], device, epi, bias, ex["math_fidelity"])[
                :4
            ]
            plans.append((grid, blk, _PD.split_cost_terms(geom, grid, blk)))
        tag = "RG_DIFF" if _fmt(*plans[0][:2]) != _fmt(*plans[1][:2]) else "RG_SAME"
        print(f"\n{tag} {_id(i, case)}")
        for mode, (g, bl, t) in zip((0, 2), plans):
            print(f"   ragged={mode}: {_fmt(g, bl)} cost={[round(x) for x in t]}")


CASES = [(i, c) for i, c in enumerate(LOOSE_CASES) if _ONLY and i in _ONLY]


@pytest.mark.parametrize("idx,case", CASES, ids=[_id(i, c) for i, c in CASES])
def test_loose_run(device, idx, case, monkeypatch):
    import torch  # local: no global torch import under ttnn/

    for kv in filter(None, os.environ.get("G1MM_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        assert hasattr(_PD, k.strip()), k
        monkeypatch.setattr(_PD, k.strip(), ast.literal_eval(v.strip()))
    monkeypatch.setattr(_PD, "ABLATE_DEFINES", os.environ.get("G1_MINIMAL_MATMUL_KNOBS", ""))
    plan = {}
    orig = _PD.choose_split

    def split(geom, gx, gy, budget):
        r = orig(geom, gx, gy, budget)
        plan["p"] = r
        return r

    monkeypatch.setattr(_PD, "choose_split", split)
    ta, a, b, bias = _tensors(device, case)
    ex = case["extras"]
    kw = {}
    if ex.get("memory_config") == "dram":
        kw["memory_config"] = ttnn.DRAM_MEMORY_CONFIG
    if "output_dtype" in ex:
        kw["dtype"] = ex["output_dtype"]
    out = g1_minimal_matmul(
        a, b, bias, compute_kernel_config=_cfg(case), fuse_swiglu=case["activation"] == "swiglu", **kw
    )
    ttnn.synchronize_device(device)
    g, bl = plan["p"]
    print(f"\nRG_RUN {_id(idx, case)} {_fmt(g, bl)} widths={_PD.ragged_widths(bl.block_n_tiles, bl.sb_w)}")
    if os.environ.get("RG_CHECK"):
        A = torch.cat([ttnn.to_torch(x).float() for x in a], -1) if isinstance(a, list) else ttnn.to_torch(a).float()
        ref = A @ ttnn.to_torch(b).float()
        if bias is not None:
            ref = ref + ttnn.to_torch(bias).float()
        if case["activation"] == "swiglu":
            from eval.golden_tests.g1_minimal_matmul.helpers import swiglu_pairs

            ref = swiglu_pairs(ref)
        got = ttnn.to_torch(out).float().reshape(ref.shape)
        pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
        print(f"RG_PCC {pcc:.6f}")
        assert pcc >= 0.999, pcc
