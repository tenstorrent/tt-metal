# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kwalk_pass_overhead bench: runs a LOOSE_CASES model call through this experiment's COPY of the op (op_copy/),
or the real op (KWP_OP=real).

    scripts/run_safe_pytest.sh --profile --no-py-zones <this file>::test_walk -k M4096_K4096_N4096

KWP_KNOBS="NAME=VALUE;..." overrides program-descriptor module knobs of the op under test (e.g.
ABLATE_DEFINES=GM_ABLATE_DM+KWP_PACK_BLOCK). test_bitexact runs the REAL op and the copy on the same inputs and
asserts the outputs are bit-identical (correctness gate for every candidate walk). Perf is never asserted.
"""

import ast
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import ttnn

from eval.golden_tests.gen_dit_minimal_matmul_addcmul_fused.feature_spec import LOOSE_CASES

torch = pytest.importorskip("torch")

HERE = Path(__file__).parent


def _load_copy():
    name = "gm_kwp_op_copy"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, HERE / "op_copy" / "__init__.py", submodule_search_locations=[str(HERE / "op_copy")]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _real():
    from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused as fn
    from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
        gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
    )

    return fn, pd


def _copy():
    mod = _load_copy()
    return (
        mod.gen_dit_minimal_matmul_addcmul_fused,
        sys.modules["gm_kwp_op_copy.gen_dit_minimal_matmul_addcmul_fused_program_descriptor"],
    )


def _apply_knobs(monkeypatch, pd):
    for item in filter(None, os.environ.get("KWP_KNOBS", "").split(";")):
        name, value = item.split("=", 1)
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        assert hasattr(pd, name), name
        monkeypatch.setattr(pd, name, value)


def _case_id(case):
    a, b, _ = case["inputs"]
    return f"M{a[-2] * (a[0] if len(a) > 2 else 1)}_K{a[-1]}_N{b[-1]}"


def _inputs(device, case):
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
    return A, B, R, G, Z, ckc, ex.get("scalar", 1.0)


def _pcc(x, y):
    x = x.flatten().double()
    y = y.flatten().double()
    x = x - x.mean()
    y = y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()))


@pytest.mark.parametrize("case", LOOSE_CASES, ids=[_case_id(c) for c in LOOSE_CASES])
def test_walk(device, monkeypatch, case):
    fn, pd = _real() if os.environ.get("KWP_OP", "copy") == "real" else _copy()
    _apply_knobs(monkeypatch, pd)
    A, B, R, G, Z, ckc, scalar = _inputs(device, case)
    out = fn(A, B, scalar, R, G, Z, compute_kernel_config=ckc)
    ttnn.synchronize_device(device)
    a_shape, b_shape, _ = case["inputs"]
    n = b_shape[-1]
    geom, grid, blk, _ = pd.plan(A, B, out, case["fp32_dest_acc_en"], device, R, G, Z, case["extras"]["math_fidelity"])
    rd = lambda t: ttnn.to_torch(t).float()
    mm = rd(A).reshape(-1, a_shape[-1]) @ rd(B).reshape(b_shape[-2], n)
    if Z is not None:
        mm = mm + rd(Z).reshape(1, n)
    ref = rd(R).reshape(-1, n) + scalar * mm * rd(G).reshape(-1, n)
    got = ttnn.to_torch(out).float().reshape(-1, n)
    pcc = _pcc(got, ref)
    print(
        f"KWPCASE {_case_id(case)} op={os.environ.get('KWP_OP', 'copy')} knobs={os.environ.get('KWP_KNOBS', '')} "
        f"pcc={pcc:.6f} grid={grid.grid_m}x{grid.grid_n} blk={blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} "
        f"nkb={blk.num_k_blocks} sb={blk.sb_h}x{blk.sb_w}"
    )
    if "GM_ABLATE" not in os.environ.get("KWP_KNOBS", "") and "KWPX_" not in os.environ.get("KWP_KNOBS", ""):
        assert pcc >= 0.999


@pytest.mark.parametrize("case", LOOSE_CASES, ids=[_case_id(c) for c in LOOSE_CASES])
def test_bitexact(device, monkeypatch, case):
    """The copy (with KWP_KNOBS) must reproduce the real op's output bit for bit."""
    fn_r, _ = _real()
    fn_c, pd_c = _copy()
    _apply_knobs(monkeypatch, pd_c)
    A, B, R, G, Z, ckc, scalar = _inputs(device, case)
    ref = ttnn.to_torch(fn_r(A, B, scalar, R, G, Z, compute_kernel_config=ckc))
    got = ttnn.to_torch(fn_c(A, B, scalar, R, G, Z, compute_kernel_config=ckc))
    same = torch.equal(
        ref.view(torch.int16) if ref.dtype == torch.bfloat16 else ref,
        got.view(torch.int16) if got.dtype == torch.bfloat16 else got,
    )
    ndiff = int((ref != got).sum())
    print(f"KWPBIT {_case_id(case)} knobs={os.environ.get('KWP_KNOBS', '')} bitexact={same} ndiff={ndiff}")
    assert same


def _extra(a, b, wd, fp32, fid, gd=ttnn.bfloat16, bias="none"):
    return {
        "inputs": (a, b, (1, 1, b[-1])),
        "weight_dtype": wd,
        "gate_dtype": gd,
        "bias": bias,
        "fp32_dest_acc_en": fp32,
        "extras": {"math_fidelity": fid, "scalar": 1.0},
    }


_F = ttnn.MathFidelity
EXTRA_CASES = [
    _extra((1, 1024, 2048), (2048, 2048), ttnn.bfloat16, False, _F.LoFi),  # 16-bit DEST: 8-tile subblocks
    _extra((1, 1024, 2048), (2048, 2048), ttnn.bfloat8_b, True, _F.HiFi4),
    _extra((1, 512, 5120), (5120, 8704), ttnn.bfloat8_b, True, _F.HiFi2),  # ragged N candidates
    _extra((1, 256, 3072), (3072, 1536), ttnn.bfloat16, False, _F.HiFi2),  # column walk, 16-bit DEST
    _extra((1, 512, 1024), (1024, 1024), ttnn.float32, True, _F.HiFi4, ttnn.float32, "bias"),
    _extra((1, 2048, 6144), (6144, 3072), ttnn.bfloat4_b, True, _F.LoFi),
]


@pytest.mark.parametrize("case", EXTRA_CASES, ids=[f"x{i}" for i in range(len(EXTRA_CASES))])
def test_bitexact_extra(device, monkeypatch, case):
    fn_r, _ = _real()
    fn_c, pd_c = _copy()
    _apply_knobs(monkeypatch, pd_c)
    A, B, R, G, Z, ckc, scalar = _inputs(device, case)
    out_r = fn_r(A, B, scalar, R, G, Z, compute_kernel_config=ckc)
    ref = ttnn.to_torch(out_r)
    got = ttnn.to_torch(fn_c(A, B, scalar, R, G, Z, compute_kernel_config=ckc))
    geom, grid, blk, _ = pd_c.plan(
        A, B, out_r, case["fp32_dest_acc_en"], device, R, G, Z, case["extras"]["math_fidelity"]
    )
    same = torch.equal(ref, got)
    print(
        f"KWPBIT {case['inputs'][0]}x{case['inputs'][1]} wd={case['weight_dtype']} fp32={case['fp32_dest_acc_en']} "
        f"blk={blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} nkb={blk.num_k_blocks} sb={blk.sb_h}x{blk.sb_w} "
        f"bitexact={same} ndiff={int((ref != got).sum())}"
    )
    assert same
