# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for gen_avg_pool2d (Phase 0: bf16 in / bf16 RM out).

Measures PCC (comp_pcc), max / mean abs error (comp_allclose), relative RMS (RMS error / std of the
reference, as eval/metrics.check_output) and the got/true ratio spread (scale-bug detector: a tight
cluster around a non-1.0 constant means a uniform scale bug, a broad spread centred on 1.0 is rounding).

Gate: the golden bf16 tolerance (helpers.TOLERANCES) on PCC + the eval.metrics bf16 relative-RMS limit.
Run with `-s` to see the table printed per shape.
"""

import pytest
import torch
import torch.nn.functional as F
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc
from eval.golden_tests.gen_avg_pool2d.helpers import TOLERANCES
from ttnn.operations.gen_avg_pool2d import gen_avg_pool2d

PCC_MIN = TOLERANCES[ttnn.bfloat16][0]
REL_RMS_MAX = 0.02  # bf16 output: ~1 bf16 ulp of the reference std is ~0.4%; 2% leaves room for 1/D rounding


def _reference(x, k, s, p, ceil_mode, cip, div):
    xc = x.permute(0, 3, 1, 2)
    y = F.avg_pool2d(xc, k, s, p, ceil_mode=ceil_mode, count_include_pad=cip, divisor_override=div)
    return y.permute(0, 2, 3, 1)


# (id, NHWC shape, kernel, stride, pad, ceil_mode, count_include_pad, divisor, fp32_dest_acc_en or None)
CASES = [
    ("small_2x2s2", (1, 8, 8, 32), (2, 2), (2, 2), (0, 0), False, True, None, None),
    ("medium_3x3s2_ceil", (1, 64, 64, 64), (3, 3), (2, 2), (1, 1), True, True, None, None),
    ("overlap_9x9_excl_C290", (2, 47, 47, 290), (9, 9), (2, 2), (1, 1), False, False, None, None),
    ("large_window_36x36", (1, 48, 48, 320), (36, 36), (2, 2), (1, 1), False, False, None, None),
    ("global_aspp", (1, 32, 64, 2048), (32, 64), (1, 1), (0, 0), False, True, None, None),
    ("3x3_bf16_dest", (1, 64, 64, 64), (3, 3), (1, 1), (1, 1), False, True, None, False),
]


@pytest.mark.parametrize(
    "shape,k,s,p,ceil_mode,cip,div,fp32_acc",
    [pytest.param(*c[1:], id=c[0]) for c in CASES],
)
def test_precision_baseline(device, shape, k, s, p, ceil_mode, cip, div, fp32_acc):
    torch.manual_seed(1234)
    N, H, W, C = shape
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16).to(torch.float32)
    expected = _reference(x, k, s, p, ceil_mode, cip, div)
    tin = ttnn.from_torch(
        x.reshape(1, 1, N * H * W, C),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ckc = None
    if fp32_acc is not None:
        ckc = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=fp32_acc
        )
    out = gen_avg_pool2d(tin, N, H, W, C, list(k), list(s), list(p), ceil_mode, cip, div, compute_kernel_config=ckc)
    got = ttnn.to_torch(out).to(torch.float32).reshape(expected.shape)

    _, pcc = comp_pcc(expected, got)
    _, allclose_msg = comp_allclose(expected, got)
    err = got - expected
    max_abs = float(err.abs().max())
    mean_abs = float(err.abs().mean())
    rel_rms = float(err.pow(2).mean().sqrt()) / max(float(expected.std()), 1e-12)

    mask = torch.isfinite(got) & (expected.abs() > 1e-3)
    r = (got[mask] / expected[mask]).flatten()
    r_med = float(r.median())
    r_p5, r_p95 = (float(v) for v in torch.quantile(r[: 1 << 24].double(), torch.tensor([0.05, 0.95]).double()))

    print(
        f"\n[precision] {shape} k={k} s={s} p={p} ceil={ceil_mode} cip={cip} fp32_acc={fp32_acc}: "
        f"PCC={float(pcc):.6f} max_abs={max_abs:.4e} mean_abs={mean_abs:.4e} rel_rms={rel_rms:.4e} "
        f"ratio median={r_med:.5f} p5={r_p5:.5f} p95={r_p95:.5f} | {allclose_msg}"
    )
    assert torch.isfinite(got).all()
    assert float(pcc) >= PCC_MIN, f"PCC {pcc} < {PCC_MIN}"
    assert rel_rms <= REL_RMS_MAX, f"relative RMS {rel_rms} > {REL_RMS_MAX}"
    # scale-bug detector: the bulk of the ratios must be centred on 1.0
    assert abs(r_med - 1.0) < 0.01, f"got/true ratio median {r_med} (uniform scale bug?)"
