# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""residual_whole_block bake-off: the real op (baseline) vs the variant copy (variant/) with experiment knobs.

Run (one fresh process per measurement):
    RWB_KNOBS="RWB_A_CHUNKS=2;RWB_B_CHUNKS=2" RWB_ORDER=op,var \
    scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k focus
Each test runs the implementations in RWB_ORDER on the same inputs (one call each), prints each plan, PCC and relative
RMS vs torch (fp32 golden), and asserts the variant output is BIT-IDENTICAL to the op's (the idea changes only where /
when bytes move, never the math). Device times come from the profiler CSV (parse_csv.py), one row per call, in order.
RWB_KNOBS sets variant-module knobs; RWB_OP_KNOBS the real op's (both "NAME=VALUE;...").
"""

import ast
import hashlib
import os

import pytest
import ttnn

from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused as op_fn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as op_pd,
)
import importlib.util
import sys
from pathlib import Path

torch = pytest.importorskip("torch")  # bench-only: the torch references


def _load_variant():
    name = "gm_rwb_variant"
    if name not in sys.modules:
        here = Path(__file__).parent / "variant"
        spec = importlib.util.spec_from_file_location(
            name, here / "__init__.py", submodule_search_locations=[str(here)]
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return (
        sys.modules[name].gen_dit_minimal_matmul_addcmul_fused,
        sys.modules[name + ".gen_dit_minimal_matmul_addcmul_fused_program_descriptor"],
    )


var_fn, var_pd = _load_variant()

_LOFI, _HIFI2, _HIFI4 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4
_BF16, _BFP8, _F32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32

# (id, M, K, N, fidelity, fp32_dest, gate kind, bias, weight/residual dtype, output dtype, scalar)
CASES = [
    ("focus", 4096, 4096, 4096, _LOFI, True, "broadcast", False, _BF16, _BF16, 1.0),  # LOOSE_CASES[0] Qwen wo
    ("flux", 2048, 6144, 3072, _HIFI2, True, "broadcast", False, _BF16, None, 1.0),  # LOOSE_CASES[1] FLUX to_out
    # domain sweep
    ("dom_wo_full_gate", 4096, 4096, 4096, _LOFI, True, "full", False, _BF16, None, 1.0),
    ("dom_wo_dest16", 4096, 4096, 4096, _LOFI, False, "broadcast", False, _BF16, None, 1.0),
    ("dom_wo_bfp8_b", 4096, 4096, 4096, _LOFI, True, "broadcast", False, _BFP8, None, 1.0),
    ("dom_wo_out_f32", 4096, 4096, 4096, _LOFI, True, "broadcast", False, _BF16, _F32, 1.0),
    ("dom_klein_2048", 2048, 3072, 1536, _HIFI2, True, "broadcast", False, _BF16, None, 1.0),
    ("dom_klein_8192", 8192, 3072, 1536, _HIFI2, True, "broadcast", False, _BF16, None, 1.0),
    ("dom_mid_full_bias", 1024, 2048, 2048, _HIFI4, True, "full", True, _BF16, None, -0.75),
    ("dom_w_down", 4096, 12288, 4096, _LOFI, True, "broadcast", False, _BF16, _BF16, 1.0),
]


def _apply(env, mod, monkeypatch):
    for item in filter(None, os.environ.get(env, "").split(";")):
        name, value = item.split("=", 1)
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        assert hasattr(mod, name), name
        monkeypatch.setattr(mod, name, value)


def _metrics(actual, expected):
    a = actual.flatten().double()
    e = expected.flatten().double()
    ac, ec = a - a.mean(), e - e.mean()
    pcc = float((ac * ec).sum() / torch.sqrt((ac * ac).sum() * (ec * ec).sum()))
    rms = float(torch.sqrt(((a - e) ** 2).mean()) / e.std())
    return pcc, rms


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_rwb(device, monkeypatch, case):
    _apply("RWB_KNOBS", var_pd, monkeypatch)
    _apply("RWB_OP_KNOBS", op_pd, monkeypatch)
    cid, m, k, n, fid, fp32_dest, gate_kind, has_bias, wdt, odt, scalar = case
    torch.manual_seed(0)
    a = torch.randn(1, m, k)
    b = torch.randn(k, n) / 64.0
    r = torch.randn(1, m, n)
    g = torch.randn(1, m, n) if gate_kind == "full" else torch.randn(1, 1, n)
    z = torch.randn(1, n) if has_bias else None
    to = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    A, B, R, G = to(a, _BF16), to(b, wdt), to(r, wdt), to(g, _BF16)
    Z = to(z, wdt) if z is not None else None
    back = lambda T: ttnn.to_torch(T).float()
    a_, b_, r_, g_ = back(A), back(B), back(R), back(G)
    golden = r_ + scalar * (a_ @ b_ + (back(Z) if Z is not None else 0)) * g_
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=fp32_dest, packer_l1_acc=True
    )
    impls = {"op": (op_fn, op_pd), "var": (var_fn, var_pd)}
    outs = {}
    for name in os.environ.get("RWB_ORDER", "op,var").split(","):
        fn, pd = impls[name]
        kw = {"dtype": odt} if odt is not None else {}
        out = fn(A, B, scalar, R, G, Z, compute_kernel_config=ckc, **kw)
        ttnn.synchronize_device(device)
        o = ttnn.to_torch(out)
        outs[name] = o
        geom, grid, blk, _ = pd.plan(A, B, out, fp32_dest, device, R, G, Z, fid)
        extra = ""
        if pd is var_pd:
            extra = (
                f" out_in_res={blk.out_in_residual} a_stage={var_pd.a_stage_tiles(blk)} b_stage={var_pd.b_stage_tiles(blk)}"
                f" stage_in_out={var_pd.stage_in_output(grid, blk)} l1={var_pd.allocated_bytes(geom, grid, blk)}"
            )
        pcc, rms = _metrics(o.float(), golden)
        h = hashlib.sha1(
            o.contiguous().view(torch.int16 if o.dtype == torch.bfloat16 else torch.int32).numpy().tobytes()
        ).hexdigest()[:12]
        print(
            f"RWB {cid} impl={name} grid={grid.grid_m}x{grid.grid_n} blk={blk.block_m_tiles}x{blk.block_n_tiles}x"
            f"{blk.block_k_tiles} nkb={blk.num_k_blocks} sb={blk.sb_h}x{blk.sb_w} rows={blk.rows_resident} "
            f"mode={pd.operand_mode(geom, grid, blk)} split={pd.r1a_split(geom, grid, blk)}{extra} "
            f"pcc={pcc:.6f} rms={rms:.5f} sha={h}"
        )
    if "op" in outs and "var" in outs:
        assert torch.equal(outs["op"], outs["var"]), "variant output differs from the op's"
