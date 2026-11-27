# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf tooling (not a gate), Refinement 4: the second perf-flagged LOOSE_CASE -- prompt-stream QKV (1, 256, 6144) x
(6144, 9216), 3 chunks, HiFi2, fp32 DEST (R1b-bank, DRAM-bound on 113 MB of B) -- and time_mod (1, 1, 6144) fp32 x
(6144, 52224) bf16 + bias, 17 bf16 chunks (the same regime at M = 1), run under host-knob variants / payload ablations,
one dispatch each, for `run_safe_pytest.sh --profile` (device kernel time per variant in the CSV, in parametrization
order). Each non-ablated variant also checks PCC. Opt-in: G1_MINIMAL_MATMUL_SPLIT_PERF=1; G1_R4_CASES /
G1_R4_VARIANTS (comma lists) select a slice.

Measured (p300c, 110 cores, one fresh-cache profiled run each; Refinement 4), manhattan -> east placement (default):
prompt 291.7 -> 256.2 us (B only 268.0 -> 240.7), time_mod 1432.1 -> 1299.7, mid_512 145.4 -> 143.9,
prompt_bias_gelu 337.3 -> 307.5, prompt_swiglu 545.2 -> 497.6, m128_bias 138.7 -> 118.3. Under the old placement:
ahead2 / 3 / 4 301.9 / 339.3 / 342.3, depth3 / 5 / 6 293.7 / 285.7 / 279.9. Under the new one: ahead2 254.1,
depth5 / 6 / 8 253.6 / 249.9 / 252.5 (default repeats 247.8-259.8: noise)."""

from __future__ import annotations

import os

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

pytestmark = pytest.mark.skipif(
    os.environ.get("G1_MINIMAL_MATMUL_SPLIT_PERF") != "1", reason="perf tooling: set G1_MINIMAL_MATMUL_SPLIT_PERF=1"
)

# case -> (A shape, B shape, chunks, A dtype, bias, math_approx_mode, output dtype[, op kwargs])
CASES = {
    "prompt": ((1, 256, 6144), (6144, 9216), 3, ttnn.bfloat16, False, True, None),
    "time_mod": ((1, 1, 6144), (6144, 52224), 17, ttnn.float32, True, False, ttnn.bfloat16),
    # guard set: other shapes on the bank-local split
    "mid_512": ((1, 512, 5120), (5120, 3072), 3, ttnn.bfloat16, False, True, None),
    "prompt_bias_gelu": (
        (1, 256, 6144),
        (6144, 9216),
        3,
        ttnn.bfloat16,
        True,
        True,
        None,
        {"fused_activation": (ttnn.UnaryOpType.GELU, False)},
    ),
    "prompt_swiglu": ((1, 256, 6144), (6144, 18432), 1, ttnn.bfloat16, False, True, None, {"fuse_swiglu": True}),
    "m128_bias": ((1, 128, 4096), (4096, 6144), 2, ttnn.bfloat16, True, True, None),
}

# Variant -> host knob overrides. Selected with G1_R4_VARIANTS (comma list; default: all).
VARIANTS = {
    "default": {},
    "abl_b": {"ABLATE_DEFINES": "GM_ABLATE_B"},
    "abl_a": {"ABLATE_DEFINES": "GM_ABLATE_A+GM_ABLATE_A_SEND"},
    "abl_compute": {"ABLATE_DEFINES": "SKIP_COMPUTE+CKL_ELTWISE_CHAIN_SKIP_COMPUTE"},
    "b_only": {"ABLATE_DEFINES": "SKIP_COMPUTE+CKL_ELTWISE_CHAIN_SKIP_COMPUTE+GM_ABLATE_A+GM_ABLATE_A_SEND"},
    "abl_all": {
        "ABLATE_DEFINES": "SKIP_COMPUTE+CKL_ELTWISE_CHAIN_SKIP_COMPUTE+GM_ABLATE_A+GM_ABLATE_A_SEND+GM_ABLATE_B"
    },
    "depth3": {"ACT_STREAM_DEPTH": 3},
    "depth5": {"ACT_STREAM_DEPTH": 5},
    "depth6": {"ACT_STREAM_DEPTH": 6},
    "depth8": {"ACT_STREAM_DEPTH": 8},
    "depth10": {"ACT_STREAM_DEPTH": 10},
    "depth12": {"ACT_STREAM_DEPTH": 12},
    "depth6_b_only": {
        "ACT_STREAM_DEPTH": 6,
        "ABLATE_DEFINES": "SKIP_COMPUTE+CKL_ELTWISE_CHAIN_SKIP_COMPUTE+GM_ABLATE_A+GM_ABLATE_A_SEND",
    },
    "depth10_b_only": {
        "ACT_STREAM_DEPTH": 10,
        "ABLATE_DEFINES": "SKIP_COMPUTE+CKL_ELTWISE_CHAIN_SKIP_COMPUTE+GM_ABLATE_A+GM_ABLATE_A_SEND",
    },
    "manhattan": {"BANK_LOCAL_ROW_METRIC": "manhattan"},
    "manhattan_d6": {"BANK_LOCAL_ROW_METRIC": "manhattan", "ACT_STREAM_DEPTH": 6},
    "east_d6": {"ACT_STREAM_DEPTH": 6},
    "manhattan_b_only": {
        "BANK_LOCAL_ROW_METRIC": "manhattan",
        "ABLATE_DEFINES": "SKIP_COMPUTE+CKL_ELTWISE_CHAIN_SKIP_COMPUTE+GM_ABLATE_A+GM_ABLATE_A_SEND",
    },
    "near": {"BANK_LOCAL_PLACEMENT": "near"},
    "spread": {"BANK_LOCAL_PLACEMENT": "spread"},
    "no_fill": {"BANK_LOCAL_ROW_FILL": False},
    "default_rep": {},
    "ahead2": {"ACT_STREAM_B_AHEAD": 2},
    "ahead3": {"ACT_STREAM_B_AHEAD": 3},
    "ahead4": {"ACT_STREAM_B_AHEAD": 4},
    "ahead2_depth6": {"ACT_STREAM_B_AHEAD": 2, "ACT_STREAM_DEPTH": 6},
    "ahead3_depth6": {"ACT_STREAM_B_AHEAD": 3, "ACT_STREAM_DEPTH": 6},
    "ahead2_b_only": {
        "ACT_STREAM_B_AHEAD": 2,
        "ABLATE_DEFINES": "SKIP_COMPUTE+CKL_ELTWISE_CHAIN_SKIP_COMPUTE+GM_ABLATE_A+GM_ABLATE_A_SEND",
    },
}


def _selected():
    sel = os.environ.get("G1_R4_VARIANTS")
    return [v for v in VARIANTS if not sel or v in sel.split(",")]


def _knob(monkeypatch, k, v):
    monkeypatch.setattr(pd, k, v)


@pytest.mark.parametrize("variant", _selected())
@pytest.mark.parametrize("case", list(CASES))
def test_stream_variant(device, monkeypatch, case, variant):
    sel_cases = os.environ.get("G1_R4_CASES")
    if sel_cases and case not in sel_cases.split(","):
        pytest.skip("case not selected")
    for k, v in VARIANTS[variant].items():
        _knob(monkeypatch, k, v)
    a_shape, b_shape, chunks, a_dtype, bias, approx, out_dtype, *extra = CASES[case]
    op_kw = extra[0] if extra else {}
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    a = ttnn.from_torch(ta, dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=approx
    )
    kw = dict(chunks=chunks, compute_kernel_config=cfg, **op_kw)
    tbias = None
    if bias:
        tbias = torch.randn(1, b_shape[-1])
        kw["bias_tensor"] = ttnn.from_torch(tbias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    if out_dtype is not None:
        kw["dtype"] = out_dtype
    outs = g1_minimal_matmul_split(a, b, **kw)
    ttnn.synchronize_device(device)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1).flatten().double()
    a_ref = ta.to(torch.bfloat16).float() if a_dtype == ttnn.bfloat16 else ta.float()
    y = a_ref @ tb.to(torch.bfloat16).float()
    if tbias is not None:
        y = y + tbias.to(torch.bfloat16).float()
    if "fused_activation" in op_kw:
        y = torch.nn.functional.gelu(y)
    if op_kw.get("fuse_swiglu"):
        t = y.reshape(*y.shape[:-1], y.shape[-1] // 64, 2, 32)
        y = (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*y.shape[:-1], y.shape[-1] // 2)
    ref = y.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, ref]))[0, 1].item()
    rms = ((got - ref).pow(2).mean().sqrt() / ref.std()).item()
    epi = "swiglu" if op_kw.get("fuse_swiglu") else ("bias" if bias else "none")
    geom, grid, blk, _ = pd.plan(a, b, outs, True, device, epilogue=epi, math_fidelity=ttnn.MathFidelity.HiFi2)
    print(f"VARIANT {case} {variant}: {pd.regime(geom, grid, blk)} {grid} {blk} PCC={pcc:.6f} relRMS={rms:.5f}")
    if "ABLATE_DEFINES" not in VARIANTS[variant]:
        assert pcc > 0.9999 and rms < 0.02
