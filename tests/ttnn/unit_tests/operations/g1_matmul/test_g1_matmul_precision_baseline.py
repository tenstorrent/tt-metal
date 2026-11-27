# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g1_matmul (verifier, Phase 0 of the g1 API).

Measures PCC (comp_pcc), max / mean abs error (comp_allclose + torch), relative RMS (RMS error / std of the
reference, as eval.metrics.check_output), ULP p99 (eval.metrics) and the got/true ratio spread (median and
p5 / p95 over finite elements whose reference is not near zero) -- the scale-bug detector: a tight cluster of
the ratio around a constant != 1 is a structural bug, a broad spread centred on 1 is rounding noise.

Shapes cover one tile, a multi-tile 2-D split, a deep-K multi-K-block walk and the PDL H pass (batched B).
Precision cells: bf16 x bf16 fp32 DEST HiFi4, bf8b x bf8b 16-bit DEST HiFi4, fp32 x bf16 fp32 DEST HiFi4, and
the PDL model config (bf8b, LoFi, 16-bit DEST). Gates: helpers.TOLERANCES / LOW_FIDELITY_TOLERANCES.

Print the table with `-s`.
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from eval.golden_tests.g1_matmul.helpers import (
    LOW_FIDELITY_TOLERANCES,
    TOLERANCES,
    create_ttnn_input_tensor,
    quantize,
)
from eval.metrics import compute_metrics_torch
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g1_matmul import g1_matmul

BF16, BF8, FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
HIFI4, LOFI = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.LoFi

SHAPES = [
    ((1, 32, 32), (32, 32)),  # one tile
    ((1, 384, 1536), (1536, 1024)),  # multi-tile 2-D split (R1 / R1a)
    ((1, 64, 8192), (8192, 256)),  # deep K: multi-K-block walk (cb_partials)
    ((1, 8, 512, 128), (1, 8, 128, 1024)),  # PDL H pass shape, batched B (R1d), 8 channels
]

# (A dtype, B dtype, fp32_dest_acc_en, fidelity)
CELLS = [
    (BF16, BF16, True, HIFI4),
    (BF8, BF8, False, HIFI4),
    (FP32, BF16, True, HIFI4),
    (BF8, BF8, False, LOFI),
]


def _id(s):
    return "A" + "x".join(map(str, s[0])) + "_B" + "x".join(map(str, s[1]))


def _cell_id(c):
    return f"{c[0]}-{c[1]}-acc{int(c[2])}-{str(c[3]).split('.')[-1]}"


def _ratio_spread(actual, expected):
    """(median, p5, p95) of actual/expected over finite elements whose |reference| is above 10% of its std."""
    thresh = 0.1 * expected.std().item()
    mask = torch.isfinite(actual) & (expected.abs() > thresh)
    r = (actual[mask] / expected[mask]).double()
    q = torch.quantile(r[: 1 << 20], torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))
    return q[1].item(), q[0].item(), q[2].item()


@pytest.mark.parametrize("cell", CELLS, ids=_cell_id)
@pytest.mark.parametrize("shapes", SHAPES, ids=_id)
def test_precision_baseline(device, shapes, cell):
    dtype, weight_dtype, acc, fidelity = cell
    a_shape, b_shape = shapes
    torch.manual_seed(0)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    expected = torch.matmul(quantize(A, dtype), quantize(B, weight_dtype))

    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tb = create_ttnn_input_tensor(B, device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=acc, math_approx_mode=False)
    out = g1_matmul(ta, tb, compute_kernel_config=cfg)
    readback = ttnn.to_torch(out)
    actual = readback.float()
    assert list(actual.shape) == list(expected.shape)

    _, pcc = comp_pcc(expected, actual)
    _, allclose_msg = comp_allclose(expected, actual)
    m = compute_metrics_torch(actual, expected, readback_dtype=readback.dtype)
    mean_abs = (actual - expected).abs().mean().item()
    med, p5, p95 = _ratio_spread(actual, expected)
    print(
        f"\nPRECISION {_id(shapes)} {_cell_id(cell)}: PCC={pcc:.7f} max_abs={m.max_abs_diff:.5f} "
        f"mean_abs={mean_abs:.6f} rel_rms={m.rms:.5f} ulp_p99={m.ulp_p99} "
        f"ratio median={med:.5f} p5={p5:.4f} p95={p95:.4f} ({allclose_msg})"
    )

    table = TOLERANCES if fidelity == HIFI4 else LOW_FIDELITY_TOLERANCES
    pcc_min, rms_max = table[(dtype, acc)]
    assert pcc >= pcc_min, f"PCC {pcc} < {pcc_min}"
    assert m.rms <= rms_max, f"relative RMS {m.rms} > {rms_max}"
    # Scale-bug detector: a uniform scale / structural bug clusters the got/true ratio TIGHTLY around a constant
    # != 1. A median off 1 with a broad spread is rounding bias: measured on the 16-bit DEST path (bf16 DEST +
    # Float16_b packer-L1 partials), median 1.005 / 1.0085 at K = 1536 / 8192 with p5..p95 ~0.965..1.055, while
    # fp32 DEST stays at 0.9997..1.0000 (verification_report.md, Precision Baseline).
    tight = (p95 - p5) < 0.02
    assert not (tight and abs(med - 1.0) > 0.005), f"got/true ratio clusters at {med} (p5 {p5}, p95 {p95}): scale bug"
