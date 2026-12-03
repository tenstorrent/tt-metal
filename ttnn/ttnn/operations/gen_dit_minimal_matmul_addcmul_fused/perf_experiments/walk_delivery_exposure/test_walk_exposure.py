# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""walk_delivery_exposure bench: runs a LOOSE_CASES model call through the experiment's COPY of the op (op_copy/),
or through the real op (WDE_OP=real), checks PCC / relative RMS against torch, and prints the plan.

    scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k M4096_K4096_N4096

WDE_KNOBS="NAME=VALUE;..." overrides program-descriptor module knobs of the op under test (the copy by default).
Correctness is the only assertion (PCC >= 0.999); timings come from the profiler CSV.
"""

import ast
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import ttnn

from eval.golden_tests.gen_dit_minimal_matmul_addcmul_fused.feature_spec import LOOSE_CASES

torch = pytest.importorskip("torch")  # bench-only: the torch references

HERE = Path(__file__).parent


def _load_copy():
    name = "gm_wde_op_copy"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, HERE / "op_copy" / "__init__.py", submodule_search_locations=[str(HERE / "op_copy")]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _op():
    if os.environ.get("WDE_OP", "copy") == "real":
        from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused as fn
        from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
            gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
        )

        return fn, pd
    mod = _load_copy()
    pd = sys.modules["gm_wde_op_copy.gen_dit_minimal_matmul_addcmul_fused_program_descriptor"]
    return mod.gen_dit_minimal_matmul_addcmul_fused, pd


def _case_id(case):
    a, b, _ = case["inputs"]
    return f"M{a[-2] * (a[0] if len(a) > 2 else 1)}_K{a[-1]}_N{b[-1]}"


@pytest.fixture
def op(monkeypatch):
    fn, pd = _op()
    for item in filter(None, os.environ.get("WDE_KNOBS", "").split(";")):
        name, value = item.split("=", 1)
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        assert hasattr(pd, name), name
        monkeypatch.setattr(pd, name, value)
    return fn, pd


def _pcc(x, y):
    x = x.flatten().double()
    y = y.flatten().double()
    x = x - x.mean()
    y = y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()))


@pytest.mark.parametrize("case", LOOSE_CASES, ids=[_case_id(c) for c in LOOSE_CASES])
def test_walk(device, op, case):
    fn, pd = op
    torch.manual_seed(0)
    a_shape, b_shape, g_shape = case["inputs"]
    ex = case["extras"]
    n = b_shape[-1]
    to = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    a_t = torch.randn(a_shape)
    b_t = torch.randn(b_shape) / 64.0
    r_t = torch.randn(list(a_shape[:-1]) + [n])
    g_t = torch.randn(g_shape)
    z_t = torch.randn(1, n) if case["bias"] == "bias" else None
    A = to(a_t)
    B = to(b_t, case["weight_dtype"])
    R = to(r_t, case["weight_dtype"])
    G = to(g_t, case["gate_dtype"])
    Z = to(z_t, case["weight_dtype"]) if z_t is not None else None
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ex["math_fidelity"],
        math_approx_mode=ex.get("math_approx_mode", False),
        fp32_dest_acc_en=case["fp32_dest_acc_en"],
        packer_l1_acc=True,
    )
    scalar = ex.get("scalar", 1.0)
    out = fn(A, B, scalar, R, G, Z, compute_kernel_config=ckc)
    ttnn.synchronize_device(device)
    geom, grid, blk, _ = pd.plan(A, B, out, case["fp32_dest_acc_en"], device, R, G, Z, ex["math_fidelity"])
    # Reference from the device-rounded inputs.
    rd = lambda t: ttnn.to_torch(t).float()
    mm = rd(A).reshape(-1, a_shape[-1]) @ rd(B).reshape(b_shape[-2], n)
    if Z is not None:
        mm = mm + rd(Z).reshape(1, n)
    ref = rd(R).reshape(-1, n) + scalar * mm * rd(G).reshape(-1, n)
    got = ttnn.to_torch(out).float().reshape(-1, n)
    pcc = _pcc(got, ref)
    rel_rms = float((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
    print(
        f"WDECASE {_case_id(case)} op={os.environ.get('WDE_OP', 'copy')} knobs={os.environ.get('WDE_KNOBS', '')} "
        f"pcc={pcc:.6f} rel_rms={rel_rms:.5f} grid={grid.grid_m}x{grid.grid_n} "
        f"blk={blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} nkb={blk.num_k_blocks} "
        f"sb={blk.sb_h}x{blk.sb_w} rows={blk.rows_resident} split={pd.r1a_split(geom, grid, blk)}"
    )
    assert pcc >= 0.999
