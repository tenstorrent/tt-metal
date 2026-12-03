# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""epilogue_in_last_kblock whole-op A/B: the REAL op (baseline sequencing) vs this experiment's COPY (op_copy/, the
epilogue run row group by row group inside the raw walk's last K-block), same inputs, one device session.

    scripts/run_safe_pytest.sh --profile --no-py-zones --run-all <this file> -k <case>

EILK_ORDER (default "op,var") picks which run and in what order; EILK_KNOBS="NAME=VALUE;..." sets copy knobs
(EPI_IN_LAST_KBLOCK=False makes the copy the baseline sequencing). Device ns come from the profiler CSV
(parse_csv.py, one row per call, in call order). Correctness: the copy must be BIT-IDENTICAL to the real op (the idea
only reorders compute), and both are PCC-checked against torch.
"""

import ast
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import ttnn

from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused as op_fn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as op_pd,
)

torch = pytest.importorskip("torch")  # bench-only: the torch references


def _load_variant():
    name = "gm_eilk_variant"
    if name not in sys.modules:
        here = Path(__file__).parent / "op_copy"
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
_L1 = ttnn.L1_MEMORY_CONFIG

# (id, A shape, N, fidelity, fp32_dest, gate kind, bias, weight/residual dtype, scalar, A memory config, gate dtype)
CASES = [
    # LOOSE_CASES (model calls)
    ("L0_qwen_wo", (1, 4096, 4096), 4096, _LOFI, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("L1_flux_to_out", (1, 2048, 6144), 3072, _HIFI2, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("L2_flux_prompt", (1, 256, 6144), 3072, _HIFI2, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("L3_flux_8192", (1, 8192, 6144), 3072, _HIFI2, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("L4_klein_2048", (1, 2048, 3072), 1536, _HIFI2, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("L5_klein_prompt", (1, 256, 3072), 1536, _HIFI2, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("L6_klein_8192", (1, 8192, 3072), 1536, _HIFI2, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("L7_wan_480p", (1, 1, 16384, 5120), 2560, _HIFI2, True, "broadcast", True, _BF16, 1.0, None, _BF16),
    ("L8_wan_720p", (1, 1, 37824, 5120), 2560, _HIFI2, True, "broadcast", True, _BF16, 1.0, None, _BF16),
    ("L9_qwen_w_down", (1, 4096, 12288), 4096, _LOFI, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    # guard paths (perf guard set) + epilogue variants
    ("g_wo_dest16", (1, 4096, 4096), 4096, _LOFI, False, "broadcast", False, _BF16, 0.5, None, _BF16),
    ("g_wo_full_gate", (1, 4096, 4096), 4096, _LOFI, True, "full", False, _BF16, 0.5, None, _BF16),
    ("g_a_l1_1024", (1, 1024, 4096), 4096, _HIFI2, True, "broadcast", True, _BF16, 0.5, _L1, _BF16),
    ("g_mid_full_bias", (1, 1024, 2048), 2048, _HIFI4, True, "full", True, _BF16, 0.5, None, _BF16),
    ("g_r1b_bank", (1, 256, 6144), 3072, _HIFI2, True, "broadcast", False, _BF16, 0.5, None, _BF16),
    ("g_r1e_tall", (1, 16384, 512), 128, _HIFI2, True, "broadcast", True, _BF16, 0.5, None, _BF16),
    ("g_r1g_shortk", (1, 4096, 256), 4096, _HIFI2, True, "broadcast", False, _BF16, 0.5, None, _BF16),
    ("x_dest16_bias_s", (1, 1024, 512), 768, _HIFI4, False, "broadcast", True, _BF16, 1.5, None, _BF16),
    ("x_full_bias_s", (1, 1024, 512), 768, _HIFI4, True, "full", True, _BF16, 0.5, None, _BF16),
    ("x_fp32_gate", (1, 256, 512), 384, _HIFI4, True, "broadcast", True, _BF16, 1.0, None, _F32),
    ("x_fp32_res_full", (1, 512, 1024), 768, _HIFI4, True, "full", False, _F32, 1.0, None, _F32),
    ("x_bfp8", (1, 2048, 2048), 2048, _LOFI, True, "broadcast", False, _BFP8, 1.0, None, _BF16),
    ("x_odd", (1, 416, 352), 224, _HIFI4, True, "broadcast", True, _BF16, 2.0, None, _BF16),
    ("x_multiblock", (1, 4096, 1024), 3072, _HIFI2, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("x_small", (1, 64, 128), 96, _HIFI4, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("x_ragged_gate_up", (1, 512, 5120), 8704, _LOFI, True, "broadcast", False, _BFP8, 1.0, None, _BF16),
    ("x_rg1", (1, 512, 5120), 8704, _LOFI, True, "broadcast", False, ttnn.bfloat4_b, 1.0, None, _BF16),
    ("x_rg2", (1, 1024, 1024), 2400, _HIFI2, True, "broadcast", False, _BF16, 1.0, None, _BF16),
    ("x_rg3", (1, 2048, 2048), 5600, _HIFI2, True, "broadcast", True, _BF16, 0.5, None, _BF16),
    ("x_m128_a_l1", (1, 128, 5120), 8704, _LOFI, True, "broadcast", False, _BFP8, 1.0, _L1, _BF16),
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
def test_eilk(device, monkeypatch, case):
    _apply("EILK_KNOBS", var_pd, monkeypatch)
    cid, a_shape, n, fid, fp32_dest, gate_kind, has_bias, wdt, scalar, a_mc, gdt = case
    only = [p for p in os.environ.get("EILK_ONLY", "").split(",") if p]  # case-id prefixes (the profiler wrapper
    if only and not any(cid.startswith(p) for p in only):  # splits a spaced -k expression)
        pytest.skip("EILK_ONLY")
    torch.manual_seed(0)
    k = a_shape[-1]
    a = torch.randn(a_shape)
    b = torch.randn(k, n) / (k**0.5)
    r = torch.randn(list(a_shape[:-1]) + [n])
    g = torch.randn(list(a_shape[:-1]) + [n]) if gate_kind == "full" else torch.randn([1] * (len(a_shape) - 1) + [n])
    z = torch.randn(1, n) if has_bias else None
    to = lambda t, dt, mc=None: ttnn.from_torch(
        t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc or ttnn.DRAM_MEMORY_CONFIG
    )
    A, B, R, G = to(a, _BF16, a_mc), to(b, wdt), to(r, wdt), to(g, gdt)
    Z = to(z, wdt) if z is not None else None
    back = lambda T: ttnn.to_torch(T).double()
    golden = back(R) + scalar * (back(A) @ back(B) + (back(Z) if Z is not None else 0)) * back(G)
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=fp32_dest, packer_l1_acc=True
    )
    impls = {"op": (op_fn, op_pd), "var": (var_fn, var_pd)}
    outs = {}
    runs = []
    for name in os.environ.get("EILK_ORDER", "op,var").split(","):
        fn, pd = impls[name]
        out = fn(A, B, scalar, R, G, Z, compute_kernel_config=ckc)
        ttnn.synchronize_device(device)
        o = ttnn.to_torch(out)
        outs[
            name
        ] = o  # the LAST call of each impl (g_a_l1_1024: a session's FIRST call differs from later ones, real op included)
        runs.append((name, o))
        geom, grid, blk, _ = pd.plan(A, B, out, fp32_dest, device, R, G, Z, fid)
        pcc, rms = _metrics(o.double(), golden)
        h = hashlib.sha1(o.contiguous().float().numpy().tobytes()).hexdigest()[:12]
        print(
            f"EILK {cid} impl={name} grid={grid.grid_m}x{grid.grid_n} core={grid.core_m_tiles}x{grid.core_n_tiles} "
            f"blk={blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} nkb={blk.num_k_blocks} "
            f"sb={blk.sb_h}x{blk.sb_w} rows={blk.rows_resident} wres={blk.weight_resident} ares={blk.act_resident} "
            f"mode={pd.operand_mode(geom, grid, blk)} split={pd.r1a_split(geom, grid, blk)} r1g={blk.r1g} "
            f"pcc={pcc:.6f} rms={rms:.5f} sha={h}"
        )
        assert pcc > 0.999, (cid, name, pcc)
    same = [(n, torch.equal(runs[0][1], o), float((o.float() - runs[0][1].float()).abs().max())) for n, o in runs[1:]]
    print(f"EILK {cid} vs_first({runs[0][0]}): {same}")
    if "op" in outs and "var" in outs:
        assert torch.equal(outs["op"], outs["var"]), "variant output differs from the op's"
