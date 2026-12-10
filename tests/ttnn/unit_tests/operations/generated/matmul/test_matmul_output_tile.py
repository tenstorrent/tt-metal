# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of matmul's `output_tile` argument and of fifteen more of its activations.

- `output_tile=ttnn.Tile((32, 32))` gives the same result as None; another tile, and a tile beside an
  `optional_output_tensor`, are refused;
- the fifteen activations, each applied to the finished sum: by name through the public op, and as their SFPU
  call with the plan pinned to several units per NEO and to a unit of several tiles (alt_complex_rotate90 is not
  elementwise, it pairs neighbouring columns, so a unit wider than one tile is where it would go wrong).
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    ACTIVATIONS,
    HIFI4,
    allocate_result,
    check,
    put,
    read,
    reference,
    run_program,
)
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.generated.matmul import matmul

FIFTEEN = [
    "gelu_approx",
    "sigmoid_approx",
    "exp",
    "sin",
    "cos",
    "cosh",
    "sinh",
    "abs",
    "sign",
    "square",
    "xielu",
    "alt_complex_rotate90",
    "hardmish",
    "mish",
    "mish_approx",
]


def _operands(device, M, K, N, seed=0, scale=1.0):
    torch.manual_seed(seed)
    ta = (torch.randn(1, 1, M, K) * scale).to(torch.bfloat16)
    tb = torch.randn(1, 1, K, N, dtype=torch.bfloat16)
    return ta, tb, put(ta, device), put(tb, device)


def _check(got, ta, tb, activation):
    """The product with the activation, at the PCC limit of that activation."""
    check(got, reference(ta, tb, activation=activation), ACTIVATIONS[activation][1])


def test_output_tile_32x32_is_the_default(device):
    """The 32 x 32 tile is the tile every ring carries: the same result, bit for bit."""
    _, _, a, b = _operands(device, 64, 128, 96)
    plain = ttnn.to_torch(matmul(a, b, compute_kernel_config=HIFI4))
    tiled = ttnn.to_torch(matmul(a, b, compute_kernel_config=HIFI4, output_tile=ttnn.Tile((32, 32))))
    assert torch.equal(plain, tiled)


def test_output_tile_rejections(device, expect_error):
    _, _, a, b = _operands(device, 32, 64, 128)
    # a tile that is not 32 x 32
    with expect_error(UnsupportedAxisValue, "matmul: output_tile='16x32' not in SUPPORTED"):
        matmul(a, b, output_tile=ttnn.Tile((16, 32)))
    into = put(torch.zeros(1, 1, 32, 128), device)
    # a tile beside an optional_output_tensor
    with expect_error(ValueError, "matmul: output_tile and optional_output_tensor are mutually exclusive"):
        matmul(a, b, output_tile=ttnn.Tile((32, 32)), optional_output_tensor=into)


# Inputs scaled so the product spans each function's interesting range without leaving bfloat16's (exp, cosh and sinh
# of a 64-term sum of standard normals reach e^30 otherwise, which a PCC sees as a handful of elements).
_SCALE = {"exp": 0.25, "cosh": 0.25, "sinh": 0.25}


@pytest.mark.parametrize("activation", FIFTEEN)
def test_activation_by_name(device, activation):
    """A 32 x 64 x 32 product of standard-normal operands, unscaled."""
    ta, tb, a, b = _operands(device, 32, 64, 32)
    got = read(matmul(a, b, activation=activation, compute_kernel_config=HIFI4))
    _check(got, ta, tb, activation)


@pytest.mark.parametrize("activation", ["alt_complex_rotate90", "exp", "mish", "xielu"])
@pytest.mark.parametrize(
    "knobs",
    [
        # one NEO, 8 units in 8 rounds, two K-chunks each: the matmul re-init after every unit's SFPU
        pytest.param(
            {"threads": (1, 1, 1), "max_clusters": 1, "sub_block": (1, 1), "k_block_tiles": 2, "shared": False},
            id="per_neo_8rounds",
        ),
        # a 2 x 2 unit: every DEST tile of the unit is activated, column pairs stay inside their tile
        pytest.param({"threads": (1, 1, 1), "max_clusters": 1, "sub_block": (2, 2)}, id="unit_2x2"),
    ],
)
def test_activation_every_unit(device, activation, knobs):
    ta, tb, a, b = _operands(device, 128, 128, 64, scale=_SCALE.get(activation, 1.0))
    got = read(run_program(a, b, allocate_result(a, b), HIFI4, activation=activation, **knobs))
    _check(got, ta, tb, activation)
