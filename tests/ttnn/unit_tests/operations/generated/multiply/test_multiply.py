# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""multiply on the calls the models make, against torch.

- YOLOv8's box de-scaling, boxes times strides: `multiply(a, b, dtype=bfloat16)` with b of size 1 along H, on the
  detect head's L1 buffers. The product of two bfloat16 values is exact in a 32-bit accumulator, so the result
  must equal torch's bfloat16 product bit for bit.
- The gate of a language model's MLP, silu(a) * b: `multiply(a, b, input_tensor_a_activations=[SILU],
  dtype=bfloat16, memory_config=a.memory_config())`, width-sharded in L1 at decode (Qwen3-VL's 9,728 columns,
  Llama 3.2 1B's 8,192) and interleaved in DRAM at prefill.
- The plain product on two more shapes: the smallest call with b of size 1 along H and a width that is not a
  whole number of tiles, and a large one with b of a's shape.
"""

import math

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.multiply import multiply

SILU = [ttnn.UnaryOpType.SILU]
WIDTH = "width-sharded in L1"


def _width_sharded(device, shape):
    """A width-sharded L1 config for a tile-layout tensor of `shape`: every core holds all the rows (the dims
    before the last, flattened) and a run of whole tile columns, the columns dealt evenly to the largest number
    of the device's cores that divides them."""
    padded = [1] * (2 - len(shape)) + [int(d) for d in shape]
    padded = padded[:-2] + [-(-padded[-2] // 32) * 32, -(-padded[-1] // 32) * 32]
    rows, width = math.prod(padded[:-1]), padded[-1]
    grid = device.compute_with_storage_grid_size()
    cores = next(n for n in range(min(grid.x * grid.y, width), 0, -1) if width % n == 0 and (width // n) % 32 == 0)
    return ttnn.create_sharded_memory_config(
        shape=(rows, width // cores),
        core_grid=ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _operands(device, a_shape, b_shape, placement):
    torch.manual_seed(0)
    ta, tb = torch.randn(a_shape).to(torch.bfloat16), torch.randn(b_shape).to(torch.bfloat16)
    tensors = []
    for t in (ta, tb):
        config = _width_sharded(device, tuple(t.shape)) if placement is WIDTH else placement
        tensors.append(
            ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
        )
    return ta, tb, tensors[0], tensors[1]


def _assert_exact(got, ta, tb):
    expected = (ta.float() * tb.float()).to(torch.bfloat16)
    assert got.shape == expected.shape, (got.shape, expected.shape)
    mismatch = (got.float() != expected.float()).sum().item()
    assert mismatch == 0, f"{mismatch} elements differ"


@pytest.mark.parametrize(
    "a_shape,b_shape,placement",
    [
        ((1, 4, 8400), (1, 1, 8400), ttnn.L1_MEMORY_CONFIG),  # YOLOv8l at 640 pixels: 8,400 anchors
        ((1, 4, 8400), (1, 1, 8400), ttnn.DRAM_MEMORY_CONFIG),
        ((1, 4, 400), (1, 1, 400), ttnn.L1_MEMORY_CONFIG),  # 400 anchors
    ],
    ids=["8400_l1", "8400_dram", "400_l1"],
)
def test_yolo_boxes_times_strides(device, a_shape, b_shape, placement):
    ta, tb, a, b = _operands(device, a_shape, b_shape, placement)
    out = multiply(a, b, dtype=ttnn.bfloat16)
    assert out.dtype == ttnn.bfloat16
    assert out.memory_config() == a.memory_config()
    _assert_exact(ttnn.to_torch(out), ta, tb)


@pytest.mark.parametrize(
    "shape,placement",
    [
        ((1, 1, 32, 9728), WIDTH),  # Qwen3-VL decode
        ((1, 1, 32, 8192), WIDTH),  # Llama 3.2 1B decode
        ((1, 1, 256, 8192), ttnn.DRAM_MEMORY_CONFIG),  # Llama 3.2 1B prefill, 256 rows
        ((1, 4, 1024, 9728), ttnn.DRAM_MEMORY_CONFIG),  # Qwen3-VL prefill, 4 x 1,024 rows
    ],
    ids=["qwen_decode", "llama_decode", "llama_prefill", "qwen_prefill"],
)
def test_mlp_gate_silu(device, shape, placement):
    ta, tb, a, b = _operands(device, shape, shape, placement)
    out = multiply(a, b, input_tensor_a_activations=SILU, dtype=ttnn.bfloat16, memory_config=a.memory_config())
    assert out.dtype == ttnn.bfloat16
    assert out.memory_config() == a.memory_config()
    expected = torch.nn.functional.silu(ta.double()) * tb.double()
    assert_with_pcc(expected, ttnn.to_torch(out).double(), 0.999)


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [
        ((32, 17), (1, 17)),  # rank 2, b of size 1 along H, W not a whole number of tiles
        ((2, 512, 1024), (2, 512, 1024)),  # b of a's shape, 2,048 tiles
    ],
    ids=["32x17_row", "2x512x1024"],
)
def test_product_is_exact(device, a_shape, b_shape):
    ta, tb, a, b = _operands(device, a_shape, b_shape, ttnn.DRAM_MEMORY_CONFIG)
    _assert_exact(ttnn.to_torch(multiply(a, b)), ta, tb)
