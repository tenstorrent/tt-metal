# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Precision baseline for gen_dit_minimal_matmul_addcmul_fused (verifier, Phase 0).

    out = residual + scalar * (A @ B + bias) * gate

Measures PCC (comp_pcc), max / mean abs error (comp_allclose), relative RMS (RMS error / std(reference), as
eval.metrics.check_output), bf16 ULP of the output (p50 / p99 / max), and the got / true ratio spread (median, p5, p95:
the scale-bug detector -- a tight cluster around a non-1.0 constant is a structural / scale bug, a broad spread around
1.0 is rounding noise). The reference is fp32 over the operands as the device stores them (helpers.quantize).

Gated on PCC + relative RMS together with the golden suite's limits (helpers.tolerance_for). Run with `-s` to see the
measurement table (lines starting `PRECISION`).
"""

import math

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused
from eval.golden_tests.gen_dit_minimal_matmul_addcmul_fused.helpers import quantize, tolerance_for

HIFI4, HIFI2, LOFI = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi
BF16, BFP8, BFP4, FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32

# id: (A, B, gate, bias?, scalar, A dtype, B / residual dtype, fidelity, fp32_dest_acc_en[, gate dtype (default bf16)])
CASES = {
    # small: one-K-block walk, broadcast gate
    "small_bcast": ((1, 256, 512), (512, 384), (1, 1, 384), False, -0.75, BF16, BF16, HIFI4, True),
    # medium: M > N, full gate, bias
    "medium_full_bias": ((1, 1024, 512), (512, 256), (1, 1024, 256), True, 2.0, BF16, BF16, HIFI4, True),
    # non-aligned + folded: every slice padded on its own
    "folded_m50_full": ((2, 50, 128), (128, 96), (2, 50, 96), False, -1.5, BF16, BF16, HIFI4, True),
    # deep K (multi-K-block walk, packer L1 accumulation)
    "deep_k_bcast_bias": ((1, 1, 64, 4096), (4096, 512), (1, 1, 1, 512), True, 1.0, BF16, BF16, HIFI4, True),
    # larger: FLUX.2-klein to_out (image) model call (HiFi2, multi-core R1a)
    "large_klein_hifi2": ((1, 2048, 3072), (3072, 1536), (1, 1, 1536), False, 1.0, BF16, BF16, HIFI2, True),
    # 16-bit DEST (Float16_b partials, block_k <= 8 chain)
    "dest16_deep_k": ((1, 256, 2048), (2048, 512), (1, 1, 512), True, -0.75, BF16, BF16, HIFI4, False),
    # fp32 operands under fp32 DEST
    "fp32_full": ((1, 256, 1024), (1024, 384), (1, 256, 384), True, 0.5, FP32, FP32, HIFI4, True),
    # bfp8 weights + residual
    "bfp8_weights": ((1, 512, 1024), (1024, 512), (1, 1, 512), False, 1.0, BF16, BFP8, HIFI4, True),
    # Refinement 1: gate dtypes. A float32 gate under fp32 DEST is multiplied at fp32 (UnpackToDestFp32; the broadcast
    # row materialized as a replicated tile by the reader); fp32 operands also take the residual straight to DEST.
    "fp32_gate_bcast": ((1, 256, 512), (512, 384), (1, 1, 384), True, -0.75, BF16, BF16, HIFI4, True, FP32),
    "fp32_gate_full": ((1, 1024, 512), (512, 256), (1, 1024, 256), False, 2.0, BF16, BF16, HIFI4, True, FP32),
    "fp32_all_bcast_gate": ((1, 256, 1024), (1024, 384), (1, 1, 384), True, 0.5, FP32, FP32, HIFI4, True, FP32),
    "fp32_all_full_gate": ((1, 256, 1024), (1024, 384), (1, 256, 384), False, 0.5, FP32, FP32, HIFI4, True, FP32),
    "fp32_gate_bcast_deep_k": ((1, 1, 64, 4096), (4096, 512), (1, 1, 1, 512), True, 1.0, BF16, BF16, HIFI4, True, FP32),
    "fp32_gate_bcast_dest16": ((1, 256, 512), (512, 384), (1, 1, 384), False, -0.75, BF16, BF16, HIFI4, False, FP32),
    "bfp8_gate_full": ((1, 1024, 512), (512, 256), (1, 1024, 256), True, 2.0, BF16, BF16, HIFI4, True, BFP8),
    "bfp4_gate_bcast": ((1, 256, 512), (512, 384), (1, 1, 384), True, -0.75, BF16, BF16, HIFI4, True, BFP4),
}


def _reference(A, W, scalar, R, G, Z):
    n = W.shape[-1]
    y = torch.matmul(A, W.reshape(W.shape[-2], n))
    if Z is not None:
        y = y + Z.reshape(n)
    g = G.reshape(n) if G.shape[-2] == 1 else G.reshape(y.shape)
    return R.reshape(y.shape) + scalar * y * g


def _bf16_ulp_stats(got, ref):
    """|got - ref| in units of the bf16 ULP of the reference (2^(e - 7) for |ref| in [2^e, 2^(e+1)))."""
    r = ref.abs().clamp_min(torch.finfo(torch.float32).tiny)
    ulp = torch.pow(2.0, torch.floor(torch.log2(r)) - 7)
    u = ((got - ref).abs() / ulp).flatten()
    return u.median().item(), torch.quantile(u[: 1 << 24], 0.99).item(), u.max().item()


def _ratio_spread(got, ref):
    mask = ref.abs() > 1e-3 * ref.abs().max()
    r = (got[mask] / ref[mask]).flatten()[: 1 << 24]
    return r.median().item(), torch.quantile(r, 0.05).item(), torch.quantile(r, 0.95).item()


@pytest.mark.parametrize("case", list(CASES), ids=list(CASES))
def test_precision_baseline(device, case):
    a_shape, b_shape, g_shape, has_bias, scalar, a_dt, w_dt, fidelity, fp32_acc, *rest = CASES[case]
    g_dt = rest[0] if rest else BF16
    torch.manual_seed(0)
    k, n = b_shape[-2], b_shape[-1]
    A = torch.randn(a_shape)
    W = torch.randn(b_shape) / math.sqrt(k)
    R = torch.randn(list(a_shape[:-1]) + [n])
    G = torch.randn(g_shape) * 0.5 + 1.0
    Z = torch.randn(1, n) * 0.5 if has_bias else None

    to = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    ckc = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=fp32_acc, math_approx_mode=False)
    out = gen_dit_minimal_matmul_addcmul_fused(
        to(A, a_dt),
        to(W, w_dt),
        scalar,
        to(R, w_dt),
        to(G, g_dt),
        to(Z, w_dt) if has_bias else None,
        compute_kernel_config=ckc,
    )
    got = ttnn.to_torch(out).float()
    ref = _reference(
        quantize(A, a_dt),
        quantize(W, w_dt),
        scalar,
        quantize(R, w_dt),
        quantize(G, g_dt),
        quantize(Z, w_dt) if has_bias else None,
    )
    assert list(got.shape) == list(ref.shape)

    _, pcc = comp_pcc(ref, got)
    _, allclose_msg = comp_allclose(ref, got)
    err = got - ref
    max_abs, mean_abs = err.abs().max().item(), err.abs().mean().item()
    rel_rms = (err.pow(2).mean().sqrt() / ref.std()).item()
    u50, u99, umax = _bf16_ulp_stats(got, ref)
    rmed, r5, r95 = _ratio_spread(got, ref)
    print(
        f"\nPRECISION {case} pcc={pcc:.7f} max_abs={max_abs:.4g} mean_abs={mean_abs:.4g} rel_rms={rel_rms:.5f} "
        f"ulp_p50={u50:.1f} ulp_p99={u99:.1f} ulp_max={umax:.0f} ratio_med={rmed:.5f} ratio_p5={r5:.4f} "
        f"ratio_p95={r95:.4f} ({allclose_msg})"
    )

    pcc_min, rms_max = tolerance_for(a_dt, fp32_acc, {"math_fidelity": fidelity})
    assert pcc >= pcc_min, f"PCC {pcc} < {pcc_min}"
    assert rel_rms <= rms_max, f"relative RMS {rel_rms} > {rms_max}"
    # Scale-bug detector: rounding noise centres the got / true ratio on 1.0.
    assert abs(rmed - 1.0) < 1e-2, f"got / true ratio median {rmed}: a uniform scale error"
