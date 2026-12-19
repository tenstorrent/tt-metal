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


# The reflection arm takes sin(pi * frac(x)), and frac is x - trunc(x), so just above a negative
# integer frac sits near -1 and the pi * frac product throws away most of the distance to the
# pole. Sixty-four offsets from 1e-6 to 1e-2 on each side stay representable next to every pole
# (smaller offsets collapse to the integer itself at -5) and pin both directions.
_POLES = [-1.0, -2.0, -3.0, -5.0]
_POLE_OFFSETS = torch.logspace(-6, -2, 64, dtype=torch.float64)


@pytest.mark.parametrize("pole", _POLES)
def test_lgamma_reflection_near_negative_integers(device, pole):
    values = torch.cat([pole + _POLE_OFFSETS, pole - _POLE_OFFSETS]).to(torch.float32)
    padded = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    padded.view(-1)[: values.numel()] = values

    tt_in = ttnn.from_torch(padded, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.lgamma(tt_in)).view(-1)[: values.numel()].double()
    ref = torch.lgamma(values.double())

    rel = (got - ref).abs() / ref.abs()
    worst = rel.argmax().item()
    assert rel.max().item() <= 5.1e-4, (
        f"lgamma({values[worst].item():.9g}) is {rel[worst].item():.2e} off "
        f"(got {got[worst].item():.9g}, want {ref[worst].item():.9g})"
    )
