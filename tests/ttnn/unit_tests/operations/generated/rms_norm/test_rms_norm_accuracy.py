# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The accuracy of rms_norm on the models' shapes and on the widest rows, under both accumulators: the PCC, the
relative RMS error and the scale of the result.

The limits are (PCC >= 0.99, relative RMS <= 0.13) with the 16-bit accumulator and (PCC >= 0.999, relative RMS <=
0.011) with the 32-bit one (rms_norm_test_utils.ACCURACY). Relative RMS is here the RMS error divided by the
reference's standard deviation. A result in an MX format is compared with the reference rounded to the format, at the
PCC tt-metal's own tests ask of the format, with no limit on the relative RMS.

The scale is the median of got / reference over the references that are clearly not zero: a tight cluster away from
1.0 is a scale error, which a PCC does not see.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    ACCURACY,
    as_stored,
    mx_pcc,
    pcc as pcc_of,
    reference,
)


def _config(fp32):
    # HiFi4 and the approximation mode with the 16-bit accumulator, HiFi2 without it with the 32-bit one.
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


def _measure(got, expected):
    """(PCC, relative RMS, median of got / expected) of a result against its reference."""
    rel_rms = ((got - expected).pow(2).mean().sqrt() / expected.std()).item()
    mask = torch.isfinite(got) & (expected.abs() > 1e-2 * expected.abs().max())
    ratio = (got[mask] / expected[mask]).float().median().item()
    return pcc_of(got, expected), rel_rms, ratio


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,eps",
    [
        ((1, 1, 8, 128), 1e-6),  # Qwen3-VL's head width, one partial tile-row
        ((1, 1, 32, 2048), 1e-5),  # Llama 3.2 1B's hidden width
        ((1, 1, 128, 4096), 1e-12),  # wide, several tile-rows
        ((1, 1, 32, 8192), 1e-6),  # the widest row: the longest accumulation in DEST
    ],
    ids=["8x128", "32x2048", "128x4096", "32x8192"],
)
def test_accuracy(device, shape, eps, fp32):
    torch.manual_seed(42)
    width = shape[-1]
    tx = torch.randn(*shape, dtype=torch.float32).to(torch.bfloat16)
    tg = torch.randn(1, 1, -(-width // 32), 32, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    g = ttnn.from_torch(tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    got = ttnn.to_torch(rms_norm(x, epsilon=eps, weight=g, compute_kernel_config=_config(fp32))).double()
    pcc, rel_rms, ratio = _measure(got, reference(tx, eps, weight=tg))

    pcc_min, rms_max = ACCURACY[fp32]
    assert pcc >= pcc_min and rel_rms <= rms_max, (pcc, rel_rms)
    # With the 32-bit accumulator the ratio is centred on 1. With the 16-bit one, the sum of squares folded tile after
    # tile into a bfloat16 DEST loses low bits at every add, so the row sum is low and rinv high: a per-row scale that
    # grows with the row's width in tiles (about 1.4 % at 256 tiles, 0.4 % at 128, none at 64). A ratio off 1 by more
    # than that is a scale error, not accumulation.
    assert abs(ratio - 1.0) < (0.02 if not fp32 else 0.005), ratio


# One MX format of each family, integer and floating point. The weight is a bfloat16 tile-layout [1, 1, 1, W], as
# tt-metal's MX tests pass it.
MX_FAMILIES = [pytest.param(ttnn.mxint8, id="mxint8"), pytest.param(ttnn.mxfp8_e4m3, id="mxfp8_e4m3")]


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("dtype", MX_FAMILIES)
@pytest.mark.parametrize(
    "shape,eps",
    [
        ((1, 1, 64, 96), 1e-5),  # the shape of tt-metal's MX tests of layernorm
        ((1, 1, 32, 2048), 1e-5),  # Llama 3.2 1B's hidden width
    ],
    ids=["64x96", "32x2048"],
)
def test_accuracy_mx(device, shape, eps, dtype, fp32):
    torch.manual_seed(42)
    width = shape[-1]
    tx = as_stored(torch.randn(*shape, dtype=torch.float32), dtype).float()
    tg = torch.randn(1, 1, 1, width, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    g = ttnn.from_torch(tg, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    out = rms_norm(x, epsilon=eps, weight=g, compute_kernel_config=_config(fp32))
    assert out.dtype == dtype
    got = ttnn.to_torch(out).double()
    expected = as_stored(reference(tx, eps, weight=tg).float(), dtype).double()
    pcc, _, ratio = _measure(got, expected)

    assert pcc >= mx_pcc(dtype), pcc
    assert abs(ratio - 1.0) < 0.02, ratio


# A float32 input beside a float32 and a bfloat16 row-major weight, and a bfloat16 input beside a float32 weight. A
# float32 input runs on the 32-bit DEST whatever the config says (the simulator has no pack of a 16-bit DEST into a
# Float32 tile); with `fp32_dest_acc_en=False` it is still held to the 16-bit limits, as the bfloat16 input is.
F32_CASES = [
    pytest.param(ttnn.float32, ttnn.float32, id="f32_in_f32_w"),
    pytest.param(ttnn.float32, ttnn.bfloat16, id="f32_in_bf16_w"),
    pytest.param(ttnn.bfloat16, ttnn.float32, id="bf16_in_f32_w"),
]


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("dtype,gamma_dtype", F32_CASES)
@pytest.mark.parametrize(
    "shape,eps",
    [((1, 1, 32, 2048), 1e-5), ((1, 1, 128, 4096), 1e-12), ((1, 1, 32, 8192), 1e-6)],
    ids=["32x2048", "128x4096", "32x8192"],
)
def test_accuracy_float32(device, shape, eps, dtype, gamma_dtype, fp32):
    torch.manual_seed(42)
    width = shape[-1]
    tx = as_stored(torch.randn(*shape, dtype=torch.float32), dtype)
    tg = as_stored(torch.randn(1, 1, -(-width // 32), 32, dtype=torch.float32), gamma_dtype)
    x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    g = ttnn.from_torch(tg, dtype=gamma_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    out = rms_norm(x, epsilon=eps, weight=g, compute_kernel_config=_config(fp32))
    assert out.dtype == dtype
    got = ttnn.to_torch(out).double()
    pcc, rel_rms, ratio = _measure(got, reference(tx, eps, weight=tg))

    pcc_min, rms_max = ACCURACY[fp32]
    assert pcc >= pcc_min and rel_rms <= rms_max, (pcc, rel_rms)
    assert abs(ratio - 1.0) < (0.02 if not fp32 else 0.005), ratio
