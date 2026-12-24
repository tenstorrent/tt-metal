# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# xlogy and pow must treat -0.0 as a zero, not a negative, and treat a subnormal pow base as a zero
# base. Full-shape same-value tensors (no broadcast) so the kernel sees the exact input, not a
# broadcast-flushed one. A bf16 pack writes NaN as inf, so bf16 may read inf where torch wants NaN.

import math

import pytest
import torch
import ttnn

NAN = float("nan")
INF = float("inf")

# (a, b, device-reference). XLOGY and most POW match torch; subnormal-base POW follows the kernel's
# "subnormal base = zero base" rule, which deviates from torch at a fractional exponent.
XLOGY = [
    (3.0, -0.0, -INF),
    (-1.0, -0.0, INF),
    (0.0, -0.0, 0.0),
    (1.0, 0.0, -INF),
    (0.0, 0.0, 0.0),
    (0.0, -5.0, 0.0),  # x == 0 short-circuits a negative y
    (3.0, -5.0, NAN),  # true-negative y
    (0.0, NAN, NAN),
    (1.0, NAN, NAN),  # non-zero x, NaN y: the log body drops the NaN, so is_nan guards it
    (0.0, INF, 0.0),  # x == 0 short-circuits even an infinite y (torch xlogy special-case)
]

POW = [
    (0.0, -0.0, 1.0),
    (-0.0, -0.0, 1.0),
    (0.0, 0.0, 1.0),
    (0.5, -0.0, 1.0),
    (1e-39, 0.0, 1.0),
    (1e-39, 2.0, 0.0),
    (1e-39, -1.0, INF),
    (1e-39, 0.5, 0.0),  # subnormal base = zero: fractional +exp -> 0 (torch ~3e-20)
    (1e-39, -0.5, INF),  # subnormal base = zero: fractional -exp -> +inf (1/0)
    (-1e-39, INF, 0.0),
    (0.0, INF, 0.0),
]


def _full(v, dt, device):
    return ttnn.from_torch(
        torch.full((1, 1, 32, 32), v, dtype=torch.float32), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device
    )


def _assert_tile(out, want, is_bf16, label):
    # Every element has the same input, so the whole tile must match; checking all lanes catches a
    # per-lane or per-face bug in the predicated blocks, not just element [0, 0, 0, 0].
    flat = out.flatten().double()
    if math.isnan(want):
        ok = torch.isnan(flat) | (torch.isinf(flat) if is_bf16 else torch.zeros_like(flat, dtype=torch.bool))
    else:
        ok = flat == want  # -0.0 == 0.0 is True, which is what the signed-zero cases want
    assert ok.all(), f"{label}: {(~ok).sum().item()}/{flat.numel()} mismatch, sample={flat[0].item()}, want {want}"


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("a, b, want", XLOGY)
def test_xlogy_signed_zero(device, dtype, a, b, want):
    out = ttnn.to_torch(ttnn.xlogy(_full(a, dtype, device), _full(b, dtype, device)))
    _assert_tile(out, want, dtype == ttnn.bfloat16, f"xlogy({a}, {b})")


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("a, b, want", POW)
def test_pow_signed_zero_subnormal(device, dtype, a, b, want):
    out = ttnn.to_torch(ttnn.pow(_full(a, dtype, device), _full(b, dtype, device)))
    _assert_tile(out, want, dtype == ttnn.bfloat16, f"pow({a}, {b})")
