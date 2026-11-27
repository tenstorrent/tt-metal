# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g1_minimal_matmul (verifier, Phase 0).

Measures PCC, max / mean abs error, relative RMS (RMS error / reference std, as eval/metrics.py), ULP p99 and the
got/true ratio spread on a few shapes across the Phase 0 SUPPORTED surface (bf16 A; bf16 / bfp8 / bfp4 B; fp32 DEST;
identity / swiglu; tensor / concat_k A; HiFi4 / HiFi2 / LoFi). The reference multiplies the operands as the device
stores them (after bfp8 / bfp4 quantization), so the numbers measure the op, not the storage format.

Gate: PCC and relative RMS together, against the golden suite's own limits (helpers.TOLERANCES at HiFi4,
helpers.LOW_FIDELITY_TOLERANCES at HiFi2 / LoFi), keyed by (output dtype, fp32_dest_acc_en).
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc
from eval.metrics import compute_metrics_torch
from eval.golden_tests.g1_minimal_matmul.helpers import LOW_FIDELITY_TOLERANCES, TOLERANCES
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

_LOFI, _HIFI2, _HIFI4 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4

# (id, A shape, B shape, K split or None, weight dtype, fidelity, swiglu)
CASES = [
    ("small_bf16_hifi4", (1, 32, 256), (256, 256), None, ttnn.bfloat16, _HIFI4, False),
    ("medium_bf16_hifi4", (1, 384, 4096), (4096, 1024), None, ttnn.bfloat16, _HIFI4, False),
    ("folded_bfp8_hifi2", (2, 3, 64, 1024), (1024, 512), None, ttnn.bfloat8_b, _HIFI2, False),
    ("concat_k_bf16_hifi2", (1, 256, 768), (768, 512), (256, 512), ttnn.bfloat16, _HIFI2, False),
    ("swiglu_bf16_hifi2", (1, 512, 3072), (3072, 2048), None, ttnn.bfloat16, _HIFI2, True),
    ("large_qwen_gate_up_bfp4_lofi", (1, 512, 5120), (5120, 8704), None, ttnn.bfloat4_b, _LOFI, False),
]


def _swiglu_ref(y):
    *lead, n = y.shape
    g = y.reshape(*lead, n // 64, 2, 32)
    return (torch.nn.functional.silu(g[..., 0, :]) * g[..., 1, :]).reshape(*lead, n // 2)


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_precision_baseline(case, device):
    name, a_shape, b_shape, k_split, w_dtype, fidelity, swiglu = case
    torch.manual_seed(1234)
    k = b_shape[-2]
    b = torch.randn(b_shape) / k**0.5
    tb = ttnn.from_torch(b, dtype=w_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b_dev = ttnn.to_torch(tb).float()
    if k_split is None:
        a = torch.randn(a_shape)
        ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        a_dev = ttnn.to_torch(ta).float()
        op_a = ta
    else:
        kp, ks = k_split
        p = torch.randn(*a_shape[:-1], kp)
        s = torch.randn(*a_shape[:-1], ks)
        tp = ttnn.from_torch(p, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        ts = ttnn.from_torch(s, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        a_dev = torch.cat([ttnn.to_torch(tp).float(), ttnn.to_torch(ts).float()], dim=-1)
        op_a = [tp, ts]

    ref = a_dev @ b_dev
    if swiglu:
        ref = _swiglu_ref(ref)

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)
    out = g1_minimal_matmul(op_a, tb, compute_kernel_config=cfg, fuse_swiglu=swiglu)
    got = ttnn.to_torch(out).float()
    assert list(got.shape) == list(ref.shape)

    _, pcc = comp_pcc(ref, got, 0.0)
    _, allclose_msg = comp_allclose(ref, got)
    m = compute_metrics_torch(got, ref, readback_dtype=torch.bfloat16)
    diff = (got - ref).abs()
    mean_abs = diff.mean().item()
    # got/true ratio over finite, non-negligible reference elements: a tight cluster around a non-1.0 constant is
    # a uniform scale (structural) bug; a broad spread centred on 1.0 is ordinary rounding noise.
    mask = torch.isfinite(ref) & (ref.abs() > 0.1 * ref.std())
    r = (got[mask] / ref[mask]).double()
    r_med = r.median().item()
    r_p5, r_p95 = torch.quantile(r[: 1 << 24], torch.tensor([0.05, 0.95], dtype=torch.float64)).tolist()

    table = TOLERANCES if fidelity == _HIFI4 else LOW_FIDELITY_TOLERANCES
    pcc_min, rms_max = table[(ttnn.bfloat16, True)]
    print(
        f"\nPRECISION {name}: A{list(a_shape)} B{list(b_shape)} w={w_dtype} {fidelity} swiglu={swiglu} | "
        f"PCC={pcc:.6f} max_abs={m.max_abs_diff:.4g} mean_abs={mean_abs:.4g} rel_rms={m.rms:.4g} "
        f"ulp_p99={m.ulp_p99:.3g} ratio_med={r_med:.5f} ratio_p5..p95={r_p5:.4f}..{r_p95:.4f} "
        f"| gate PCC>={pcc_min} rms<={rms_max} | {allclose_msg}"
    )
    assert not (m.has_inf or m.has_nan)
    # Scale-bug detector: the ratio median must sit on 1.0.
    assert abs(r_med - 1.0) < 0.01, f"got/true median {r_med} off 1.0: a uniform scale bug"
    assert pcc >= pcc_min, f"PCC {pcc} < {pcc_min}"
    assert m.rms <= rms_max, f"relative RMS {m.rms} > {rms_max}"
