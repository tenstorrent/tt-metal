# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Precision baseline for g1_minimal_matmul_split (verifier, Phase 0).

Measures PCC (comp_pcc), max / mean abs error (comp_allclose + torch), relative RMS (RMS error / std of the
reference, as eval.metrics.check_output), ULP p99 (eval.metrics) and the got/true ratio spread (the scale-bug
detector: a tight cluster around a non-1.0 constant is a structural bug, a broad spread around 1.0 is rounding).

The reference multiplies the operands as the device stores them (bf16 / bfloat8_b quantized), in fp32, so the
numbers are the op's own error. Gated on PCC and relative RMS together with the golden suite's tolerances
(helpers.TOLERANCES at HiFi4, LOW_FIDELITY_TOLERANCES below it), worst chunk first. One printed row per case:

    pytest -s tests/ttnn/unit_tests/operations/g1_minimal_matmul_split/test_g1_minimal_matmul_split_precision_baseline.py
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from eval.golden_tests.g1_minimal_matmul_split.helpers import LOW_FIDELITY_TOLERANCES, TOLERANCES
from eval.metrics import compute_metrics_torch
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split

TILE = 32
_BF16, _BFP8, _FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
_HIFI4, _HIFI2 = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2

# (A shape, B shape, chunks): small, medium (2-D split), small-M weight stream, larger deep-K.
SHAPES = {
    "small_32x32x96": ((32, 32), (32, 96), 3),
    "medium_512x1024x1536": ((1, 512, 1024), (1024, 1536), 3),
    "stream_256x1536x3072": ((1, 256, 1536), (1536, 3072), 3),
    "large_1024x4096x3072": ((1, 1024, 4096), (4096, 3072), 3),
}

# (id, A dtype, B dtype, output dtype, fidelity, fp32_dest_acc_en, fuse_swiglu)
CONFIGS = {
    "bf16_hifi4_fp32acc": (_BF16, _BF16, None, _HIFI4, True, False),
    "bf16_hifi2_fp32acc": (_BF16, _BF16, None, _HIFI2, True, False),  # the model config
    "bf16_hifi4_acc16": (_BF16, _BFP8, None, _HIFI4, False, False),
    "fp32a_bf16out_hifi2": (_FP32, _BF16, _BF16, _HIFI2, True, False),  # time_mod's dtypes
    "bf16_swiglu_hifi4": (_BF16, _BF16, None, _HIFI4, True, True),
}


def _quantize(t, dtype):
    if dtype == _BFP8:
        return ttnn.to_torch(ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()
    if dtype == _BF16:
        return t.to(torch.bfloat16).float()
    return t.float()


def _swiglu_pairs(y):
    *lead, n = y.shape
    t = y.reshape(*lead, n // (2 * TILE), 2, TILE)
    return (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*lead, n // 2)


def _ratio_spread(got, ref):
    """Median and p5 / p95 of got / ref over elements whose reference is not tiny (|ref| > 10% of its std)."""
    mask = ref.abs() > 0.1 * ref.std()
    r = (got[mask] / ref[mask]).double()
    q = torch.quantile(
        r[torch.randperm(r.numel())[: min(r.numel(), 1 << 20)]], torch.tensor([0.05, 0.5, 0.95]).double()
    )
    return float(q[1]), float(q[0]), float(q[2])


@pytest.mark.parametrize("config", list(CONFIGS), ids=list(CONFIGS))
@pytest.mark.parametrize("shape", list(SHAPES), ids=list(SHAPES))
def test_precision_baseline(device, shape, config):
    a_shape, b_shape, chunks = SHAPES[shape]
    a_dtype, b_dtype, out_dtype, fidelity, acc, swiglu = CONFIGS[config]
    out_dtype = out_dtype or a_dtype
    if swiglu and (b_shape[-1] // chunks) % (2 * TILE):
        pytest.skip("fuse_swiglu needs N / chunks % 64 == 0 (INVALID: odd chunk tiles)")
    torch.manual_seed(0)
    a = torch.randn(a_shape)
    b = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    a_q, b_q = _quantize(a, a_dtype), _quantize(b, b_dtype)
    ref = a_q @ b_q
    if swiglu:
        ref = _swiglu_pairs(ref)

    a_tt = ttnn.from_torch(a, dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b_tt = ttnn.from_torch(b, dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=acc, math_approx_mode=False)
    outs = g1_minimal_matmul_split(
        a_tt, b_tt, chunks=chunks, dtype=out_dtype, compute_kernel_config=cfg, fuse_swiglu=swiglu
    )
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], dim=-1)
    assert got.shape == ref.shape

    _, pcc = comp_pcc(ref, got)
    _, allclose_msg = comp_allclose(ref, got)
    diff = (got - ref).abs()
    readback = torch.float32 if out_dtype == _FP32 else torch.bfloat16
    m = compute_metrics_torch(got, ref, readback_dtype=readback)
    med, p5, p95 = _ratio_spread(got, ref)
    print(
        f"\nPRECISION {shape:24s} {config:22s} PCC={pcc:.7f} max_abs={diff.max().item():.5f} "
        f"mean_abs={diff.mean().item():.6f} rel_rms={m.rms:.5f} ulp_p99={m.ulp_p99:.1f} "
        f"ratio med={med:.5f} p5={p5:.4f} p95={p95:.4f} [{allclose_msg}]"
    )

    pcc_min, rms_max = (TOLERANCES if fidelity == _HIFI4 else LOW_FIDELITY_TOLERANCES)[(out_dtype, acc)]
    assert pcc >= pcc_min, f"PCC {pcc} < {pcc_min}"
    assert m.rms <= rms_max, f"relative RMS {m.rms} > {rms_max}"
    # Scale-bug detector: the median got/true ratio of a correct op sits near 1.0. Measured systematic biases (all
    # with a broad p5..p95 spread, i.e. rounding, not a scale bug): 16-bit DEST +0.4..+1.1 % (bf16 accumulation;
    # stock ttnn.matmul +0.3 % on the same shapes), HiFi2 -0.3 % (bf16 A) / -0.6 % (fp32 A) operand truncation.
    # A structural scale bug (a wrong scaler / broadcast / CB race) is a tight cluster far from 1.0.
    assert abs(med - 1.0) < 0.02, f"median got/true ratio {med}: a uniform scale error"
