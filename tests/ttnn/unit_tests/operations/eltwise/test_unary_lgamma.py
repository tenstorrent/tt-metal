# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Boundary coverage for lgamma's two Taylor bridges.

The fp32 arm evaluates a series around z = 1 while |z-1| is inside 0.25, and one around z = 2
while |z-2| is inside 0.25. Both series are fitted on the closed interval, so the four inputs
that sit exactly on |d| = 0.25 belong to a bridge; a strict guard sends them to the Stirling
arm instead, which is an asymptotic expansion for large z.

The assertion is scale-free on purpose: a boundary input must be no worse than the input one
step inside the bridge it belongs to. Absolute bounds would have to be re-tuned every time the
bridge coefficients move, and the property being tested is the branch selection, not the fit.
Errors within 1 float32 ULP always pass: below that, comparing two neighbors measures rounding
noise, and a correctly rounded lgamma would fail 0.75 and 1.25.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_allclose

# (boundary, the neighbour just inside the bridge it belongs to)
_BOUNDARIES = [
    (0.75, 0.7500001),
    (1.25, 1.2499999),
    (1.75, 1.7500001),
    (2.25, 2.2499998),
]


@pytest.mark.parametrize("z, inside", _BOUNDARIES)
def test_lgamma_bridge_boundary_is_no_worse_than_the_bridge(device, z, inside):
    values = torch.tensor([z, inside], dtype=torch.float32)
    padded = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    padded.view(-1)[: values.numel()] = values

    tt_in = ttnn.from_torch(padded, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.lgamma(tt_in)).view(-1)[: values.numel()].double()
    ref = torch.lgamma(values.double())

    err_boundary = abs(got[0] - ref[0]).item()
    err_inside = abs(got[1] - ref[1]).item()
    ulp = (torch.nextafter(ref[0].float(), torch.tensor(float("inf"))) - ref[0].float()).item()

    assert err_boundary <= max(2.0 * err_inside, ulp), (
        f"lgamma({z}) is off by {err_boundary:.4e} while lgamma({inside}) is off by "
        f"{err_inside:.4e} ({err_boundary / err_inside:.1f}x). The boundary is being sent to "
        f"the Stirling arm instead of the bridge it belongs to."
    )


# For x < 0.5 lgamma needs log|sin(pi * x)|. Next to a negative integer that sine is about
# pi * (distance to the integer), so the kernel has to keep that distance precise on both sides.
def _lgamma_and_reference(device, values, dtype):
    padded = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    padded.view(-1)[: values.numel()] = values
    tt_in = ttnn.from_torch(padded, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.lgamma(tt_in)).view(-1)[: values.numel()].double()
    return got, torch.lgamma(values.double())


@pytest.mark.parametrize("pole", [-1.0, -2.0, -3.0, -5.0])
def test_lgamma_float32_next_to_negative_integers(device, pole):
    """The 64 float32 values closest to the pole on each side. Measured max |err|/|ref| is 1.7e-7."""
    bits = torch.tensor(pole, dtype=torch.float32).view(torch.int32)
    steps = torch.arange(1, 65, dtype=torch.int32)
    # For a negative float32 the bit pattern grows with the magnitude: -steps is above the pole, +steps below.
    values = torch.cat([bits - steps, bits + steps]).view(torch.float32)

    got, ref = _lgamma_and_reference(device, values, ttnn.float32)
    assert_allclose(ref, got, rtol=1e-6, atol=0)


@pytest.mark.parametrize("pole, step", [(-1.0, 2.0**-8), (-2.0, 2.0**-7)])
def test_lgamma_bfloat16_just_above_negative_integers(device, pole, step):
    """The 8 bfloat16 values just above the pole, `step` apart.

    Measured max |err|/|ref| is 3.5e-3, about one rounding of the result to bfloat16.
    """
    values = pole + step * torch.arange(1, 9, dtype=torch.float32)

    got, ref = _lgamma_and_reference(device, values, ttnn.bfloat16)
    assert_allclose(ref, got, rtol=1e-2, atol=0)
