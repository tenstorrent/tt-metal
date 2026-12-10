# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A rank-0 input: a scalar is a row of one element, x / sqrt(x * x + epsilon), times a scalar weight and plus a scalar
bias when given; the result is a scalar.

  * host: a rank-0 input is one tile-row of W = 1 (a row whose W is not a multiple of 32: the column mask keeps the
    tile's padding out of the sum of squares) and the mean divides by the logical W, 1;
  * values: with and without a scalar weight and bias, in DRAM, L1 and width-sharded, epsilon large and small;
  * a residual beside a rank-0 input, and a weight or a bias that is not a scalar, are refused;
  * one device session: a rank-0 call after a rank-4 one, and before a tt-metal program.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    memory_config_for,
    program_config_for,
)

TILE = ttnn.TILE_LAYOUT


def _scalar(device, value, config=ttnn.DRAM_MEMORY_CONFIG, layout=TILE):
    return ttnn.from_torch(
        torch.tensor(value, dtype=torch.bfloat16), layout=layout, device=device, memory_config=config
    )


def _expected(x, eps, gamma=None, beta=None):
    x = torch.tensor(x, dtype=torch.bfloat16).double()
    out = x / torch.sqrt(x * x + eps)
    if gamma is not None:
        out = out * torch.tensor(gamma, dtype=torch.bfloat16).double()
    if beta is not None:
        out = out + torch.tensor(beta, dtype=torch.bfloat16).double()
    return out.item()


def _run(device, x, eps, gamma=None, beta=None, placement="DRAM"):
    config = memory_config_for(device, (), placement)
    tx = _scalar(device, x, config)
    tg = _scalar(device, gamma) if gamma is not None else None
    tb = _scalar(device, beta) if beta is not None else None
    sharded = placement == "width"
    y = rms_norm(
        tx,
        epsilon=eps,
        weight=tg,
        bias=tb,
        memory_config=tx.memory_config() if sharded else None,
        program_config=program_config_for(tx) if sharded else None,
    )
    assert list(y.shape) == []
    got = ttnn.to_torch(y).double().item()
    want = _expected(x, eps, gamma, beta)
    assert abs(got - want) <= 0.01 * abs(want) + 1e-3, f"x={x} eps={eps} g={gamma} b={beta}: {got} vs {want}"
    return y


def test_host_one_row_of_one(device):
    x = _scalar(device, 0.5)
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    blocking = artifacts.select_blocking(x, None, out)
    rows = len(blocking.groups) if blocking.regime == "split" else blocking.num_rows
    assert rows == 1
    assert artifacts.logical_width(x) == 1
    assert artifacts.width_partial(x) == 1  # the column mask


@pytest.mark.parametrize(
    "x,eps,gamma,beta,placement",
    [
        (0.7, 1e-5, None, None, "DRAM"),
        (-3.0, 1e-5, None, None, "L1"),
        (0.5, 0.25, None, None, "DRAM"),  # x / sqrt(x² + eps) = 0.5 / sqrt(0.5) ≈ 0.707
        (0.5, 0.25, 1.5, -0.25, "DRAM"),
        (-2.0, 0.25, -0.75, 0.5, "L1"),
        (0.1, 1e-6, None, 2.0, "DRAM"),  # a bias alone
        (4.0, 1e-5, 2.0, None, "width"),
        (-0.3, 0.25, 1.25, 0.125, "width"),
    ],
)
def test_values(device, x, eps, gamma, beta, placement):
    _run(device, x, eps, gamma, beta, placement)


def test_residual_refused(device, expect_error):
    x = _scalar(device, 0.5)
    with expect_error(ValueError, "a rank-0 input takes no `residual_input_tensor`"):
        rms_norm(x, epsilon=1e-5, residual_input_tensor=_scalar(device, 0.25))


def test_non_scalar_weight_refused(device, expect_error):
    x = _scalar(device, 0.5)
    weight = ttnn.from_torch(torch.ones(32, dtype=torch.bfloat16), layout=TILE, device=device)
    with expect_error(ValueError, "the `weight` of a rank-0 input must be a scalar"):
        rms_norm(x, epsilon=1e-5, weight=weight)
    # [1]: one element, but not a scalar
    one = ttnn.from_torch(torch.ones(1, dtype=torch.bfloat16), layout=TILE, device=device)
    with expect_error(ValueError, "the `weight` of a rank-0 input must be a scalar"):
        rms_norm(x, epsilon=1e-5, weight=one)
    bias = ttnn.from_torch(torch.ones(2, dtype=torch.bfloat16), layout=TILE, device=device)
    with expect_error(ValueError, "the `bias` of a rank-0 input must be a scalar"):
        rms_norm(x, epsilon=1e-5, bias=bias)


def test_one_session(device):
    """A rank-0 call after a rank-4 one, and before a tt-metal program (to_layout)."""
    tx = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16)
    rms_norm(ttnn.from_torch(tx, layout=TILE, device=device), epsilon=1e-5)
    y = _run(device, -1.5, 0.25, 0.5, 0.25, "L1")
    back = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
    assert list(back.shape) == []
    assert abs(ttnn.to_torch(back).double().item() - _expected(-1.5, 0.25, 0.5, 0.25)) < 0.01
