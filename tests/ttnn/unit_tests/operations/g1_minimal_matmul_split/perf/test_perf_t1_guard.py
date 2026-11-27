# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf tooling (not a gate), Perf 1 (this op's tournament): the guard set — every LOOSE_CASE at its exact model config
plus one representative of each other kernel path the round-1 graduations reach — one dispatch each, for
`run_safe_pytest.sh --profile` (device kernel time per case in the CSV, in parametrization order). Each case checks
PCC / relative RMS against torch. Opt-in: G1_MINIMAL_MATMUL_SPLIT_PERF=1; select cases with G1_MMS_GUARD=a,b,...
(the Tracy wrapper mangles -k expressions with spaces / brackets)."""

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

BF16, FP32 = ttnn.bfloat16, ttnn.float32
HIFI2 = ttnn.MathFidelity.HiFi2
GELU = (ttnn.UnaryOpType.GELU, False)
# name -> (A, B, chunks, A dtype, output dtype or None, bias, kwargs, approx)
CASES = {
    # LOOSE_CASES, exact config
    "focus_qkv_2304": ((1, 2304, 6144), (6144, 9216), 3, BF16, None, False, {}, True),
    "prompt_qkv_256": ((1, 256, 6144), (6144, 9216), 3, BF16, None, False, {}, True),
    "img_qkv_2048": ((1, 2048, 6144), (6144, 9216), 3, BF16, None, False, {}, True),
    "time_mod": ((1, 1, 6144), (6144, 52224), 17, FP32, BF16, True, {}, False),
    "vae_qkv_bias": ((1, 1, 16384, 512), (512, 768), 3, BF16, None, True, {}, True),
    # other kernel paths (raw epilogue walks, helper walk, R1b-bank mid)
    "qkv_2304_bias": ((1, 2304, 6144), (6144, 9216), 3, BF16, None, True, {}, True),
    "qkv_2304_gelu": ((1, 2304, 6144), (6144, 9216), 3, BF16, None, False, {"fused_activation": GELU}, True),
    "qkv_2304_swiglu": ((1, 2304, 6144), (6144, 9216), 3, BF16, None, False, {"fuse_swiglu": True}, True),
    "r1a_4096x1536x5120": ((1, 4096, 1536), (1536, 5120), 1, BF16, None, False, {}, True),
    "mid_512x5120x3072": ((1, 512, 5120), (5120, 3072), 3, BF16, None, False, {}, True),
}
if os.environ.get("G1_MMS_GUARD"):
    CASES = {c: CASES[c] for c in os.environ["G1_MMS_GUARD"].split(",")}


@pytest.mark.parametrize("case", list(CASES))
def test_guard_case(device, case):
    a_shape, b_shape, chunks, a_dtype, out_dtype, bias, kw, approx = CASES[case]
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    a = ttnn.from_torch(ta, dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    tbias, bias_t = None, None
    if bias:
        tbias = torch.randn(1, b_shape[1])
        bias_t = ttnn.from_torch(tbias, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=HIFI2, fp32_dest_acc_en=True, math_approx_mode=approx)
    if out_dtype is not None:
        kw = dict(kw, dtype=out_dtype)
    outs = g1_minimal_matmul_split(a, b, chunks=chunks, bias_tensor=bias_t, compute_kernel_config=cfg, **kw)
    ttnn.synchronize_device(device)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1).flatten().double()
    ta_d = ta.to(torch.bfloat16).float() if a_dtype == BF16 else ta
    y = ta_d @ tb.to(torch.bfloat16).float()
    if tbias is not None:
        y = y + tbias.to(torch.bfloat16).float()
    if "fused_activation" in kw:
        y = torch.nn.functional.gelu(y)
    if kw.get("fuse_swiglu"):
        t = y.reshape(*y.shape[:-1], y.shape[-1] // 64, 2, 32)
        y = (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*y.shape[:-1], y.shape[-1] // 2)
    ref = y.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, ref]))[0, 1].item()
    rms = ((got - ref).pow(2).mean().sqrt() / ref.std()).item()
    epi = "swiglu" if kw.get("fuse_swiglu") else ("bias" if bias else "none")
    geom, grid, blk, _ = pd.plan(a, b, outs, True, device, epilogue=epi, row=bias_t, math_fidelity=HIFI2)
    print(f"GUARD {case}: {pd.regime(geom, grid, blk)} {grid} {blk} PCC={pcc:.6f} relRMS={rms:.5f}")
    assert pcc > 0.9999 and rms < 0.02
