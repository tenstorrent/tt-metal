# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rank 1, rank 8, and a result without elements.

1. Rank 1 (one row of tiles) and rank 8 (broadcast within the last six dimensions) on the existing kernel paths,
   bfloat16 and float32, DRAM and L1, with and without a broadcast.
2. A result without elements is allocated with the result's shape, dtype, layout and placement, an output_tensor
   given comes back as the caller's object, and no program runs (the op dispatches nothing, which the program cache
   shows).
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import TORCH_DTYPE
from ttnn.operations.generated.add import add

PLACES = {"DRAM": ttnn.DRAM_MEMORY_CONFIG, "L1": ttnn.L1_MEMORY_CONFIG}


def _tensor(t, dtype, device, mc):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        ((512,), (512,)),
        ((50,), (1,)),
        ((512,), (4, 1, 512)),
        ((1, 2, 1, 2, 1, 2, 32, 32), (1, 2, 1, 2, 1, 2, 32, 32)),
        ((1, 1, 2, 1, 3, 1, 32, 32), (1, 1, 1, 4, 1, 2, 32, 32)),
    ],
    ids=["rank1", "rank1_scalar", "rank1_row_vs_rank3", "rank8", "rank8_leading_broadcast"],
)
def test_rank_1_and_8(device, a_shape, b_shape, dtype, place):
    torch.manual_seed(0)
    a, b = torch.randn(a_shape).to(TORCH_DTYPE[dtype]), torch.randn(b_shape).to(TORCH_DTYPE[dtype])
    out = add(_tensor(a, dtype, device, PLACES[place]), _tensor(b, dtype, device, PLACES[place]))
    expected = a.double() + b.double()
    result = ttnn.to_torch(out).double()
    assert list(out.shape) == list(expected.shape)
    if dtype == ttnn.float32:
        assert torch.equal(result, expected.to(torch.float32).double())
    else:
        assert torch.equal(result, expected.to(torch.bfloat16).double()) or torch.allclose(
            result, expected, rtol=2**-7, atol=0
        )


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize(
    "a_shape, b_shape", [((1, 1, 0, 32), (1, 1, 0, 32)), ((0,), (0,)), ((1,), (0,))], ids=["4d", "rank1", "1_and_0"]
)
def test_empty_result(device, a_shape, b_shape, place):
    a = _tensor(torch.zeros(a_shape), ttnn.bfloat16, device, PLACES[place])
    b = _tensor(torch.zeros(b_shape), ttnn.bfloat16, device, PLACES[place])
    before = device.num_program_cache_entries()
    out = add(a, b)
    assert device.num_program_cache_entries() == before  # no program ran
    assert list(out.shape) == list(torch.broadcast_shapes(a_shape, b_shape))
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    assert out.memory_config().buffer_type == PLACES[place].buffer_type
    assert ttnn.to_torch(out).numel() == 0


def test_empty_result_arguments(device):
    a = _tensor(torch.zeros((1, 1, 0, 32)), ttnn.bfloat16, device, ttnn.DRAM_MEMORY_CONFIG)
    given = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape([1, 1, 0, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG
        ),
        device,
    )
    # every argument that shapes the result does so for an empty one too
    assert add(a, a, output_tensor=given) is given
    assert add(a, a, memory_config=ttnn.L1_MEMORY_CONFIG).memory_config().buffer_type == ttnn.BufferType.L1
    assert add(a, a, dtype=ttnn.mxfp8_e4m3).dtype == ttnn.mxfp8_e4m3
    assert list(add(a, 2.0).shape) == [1, 1, 0, 32]  # a number as the second operand
