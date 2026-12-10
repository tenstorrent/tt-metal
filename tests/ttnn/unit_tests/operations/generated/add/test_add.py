# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""add against torch on the calls Llama 3.2 1B, Qwen3-VL and YOLOv8 make, and on small shapes of every alignment."""

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_ulp
from ttnn.operations.generated.add import add

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _sharded(strategy, shard_shape, cores):
    """A placement sharded in L1: `cores` shards of `shard_shape` (rows, columns), dealt row by row over the grid."""
    return {"strategy": strategy, "shard_shape": shard_shape, "cores": cores}


def _memory_config(placement, device):
    if not isinstance(placement, dict):
        return placement
    grid = device.compute_with_storage_grid_size()
    if placement["cores"] > grid.x * grid.y:
        pytest.skip(f"the call's tensors are sharded over {placement['cores']} cores, more than this device has")
    return ttnn.create_sharded_memory_config(
        shape=placement["shard_shape"],
        core_grid=ttnn.num_cores_to_corerangeset(placement["cores"], grid, row_wise=True),
        strategy=placement["strategy"],
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


HEIGHT, WIDTH = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH
LLAMA_DECODE_B = _sharded(WIDTH, (32, 64), 32)
QWEN_DECODE = _sharded(WIDTH, (32, 128), 20)
YOLO_80X80 = _sharded(HEIGHT, (256, 128), 25)
YOLO_40X40 = _sharded(HEIGHT, (64, 128), 25)

# The models' calls: bfloat16 operands in tile layout.
# (id, a's shape, b's shape, a's placement, b's placement, the result's `memory_config`, `dtype`)
# The result's `memory_config` is None (the argument is not passed), a config, or "a": the first operand's own config.
MODEL_CALLS = [
    # Llama 3.2 1B: the residual sums of the prefill and of decode, into DRAM
    ("1x1x1024x2048_into_dram", (1, 1, 1024, 2048), (1, 1, 1024, 2048), DRAM, DRAM, DRAM, None),
    ("1x1x32x2048_into_dram", (1, 1, 32, 2048), (1, 1, 32, 2048), DRAM, DRAM, DRAM, None),
    # ... and the one whose second operand is width-sharded in L1, 32 shards of [32, 64]
    ("1x1x32x2048_b_width_sharded", (1, 1, 32, 2048), (1, 1, 32, 2048), DRAM, LLAMA_DECODE_B, DRAM, ttnn.bfloat16),
    # Qwen3-VL: a bias of rank 1 added to every row, without arguments
    ("1x6x2048x3072_plus_3072", (1, 6, 2048, 3072), (3072,), DRAM, DRAM, None, None),
    # ... the residual sums of the prefill and of the vision tower, into DRAM
    ("1x1x4096x2560_into_dram", (1, 1, 4096, 2560), (1, 1, 4096, 2560), DRAM, DRAM, DRAM, ttnn.bfloat16),
    ("1x1x12288x1024_into_dram", (1, 1, 12288, 1024), (1, 1, 12288, 1024), DRAM, DRAM, DRAM, ttnn.bfloat16),
    # ... and the residual sum of decode: two width-sharded tensors, 20 shards of [32, 128], into their own config
    ("1x1x32x2560_width_sharded", (1, 1, 32, 2560), (1, 1, 32, 2560), QWEN_DECODE, QWEN_DECODE, "a", None),
    # YOLOv8: the sums of dist2bbox on the detection head's L1 buffers
    ("1x2x8400_in_l1", (1, 2, 8400), (1, 2, 8400), L1, L1, None, None),
    # ... and a bottleneck's residual sum of two height-sharded conv outputs, at 80 x 80 and at 40 x 40: 25 shards
    ("1x1x6400x128_height_sharded", (1, 1, 6400, 128), (1, 1, 6400, 128), YOLO_80X80, YOLO_80X80, None, None),
    ("1x1x1600x128_height_sharded", (1, 1, 1600, 128), (1, 1, 1600, 128), YOLO_40X40, YOLO_40X40, None, None),
]

# One small shape for each alignment of the last two dimensions to the 32 x 32 tile, at ranks 2 to 4, in both buffers.
SMALL_CALLS = [
    ("aligned_dram", (1, 1, 64, 128), (1, 1, 64, 128), DRAM, DRAM, None, None),
    ("aligned_l1", (1, 1, 64, 128), (1, 1, 64, 128), L1, L1, None, None),
    ("width_not_aligned", (1, 1, 32, 50), (1, 1, 32, 50), DRAM, DRAM, None, None),
    ("height_not_aligned", (2, 17, 64), (2, 17, 64), DRAM, DRAM, None, None),
    ("neither_aligned", (45, 70), (45, 70), L1, L1, None, None),
    ("bias_over_the_rows", (1, 1, 128, 512), (512,), DRAM, DRAM, DRAM, ttnn.bfloat16),
]


def _operand(shape, placement, device):
    """A random bfloat16 tensor as torch holds it, and the same tensor on the device in tile layout."""
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    config = _memory_config(placement, device)
    return x, ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)


@pytest.mark.parametrize(
    "a_shape, b_shape, a_placement, b_placement, memory_config, dtype",
    [call[1:] for call in MODEL_CALLS + SMALL_CALLS],
    ids=[call[0] for call in MODEL_CALLS + SMALL_CALLS],
)
def test_add_matches_torch(device, a_shape, b_shape, a_placement, b_placement, memory_config, dtype):
    torch.manual_seed(42)
    ta, a = _operand(a_shape, a_placement, device)
    tb, b = _operand(b_shape, b_placement, device)

    arguments = {}
    if memory_config is not None:
        arguments["memory_config"] = a.memory_config() if memory_config == "a" else memory_config
    if dtype is not None:
        arguments["dtype"] = dtype
    out = add(a, b, **arguments)

    assert tuple(out.shape) == a_shape
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.TILE_LAYOUT
    # Without `memory_config` the result is allocated where the first operand is.
    assert out.memory_config() == arguments.get("memory_config", a.memory_config())
    # The sum of two bfloat16 values, rounded to bfloat16: one unit in the last place is allowed.
    expected = (ta.double() + tb.double()).to(torch.bfloat16)
    assert_with_ulp(expected_result=expected, actual_result=ttnn.to_torch(out), ulp_threshold=1)


def test_add_takes_a_number(device):
    """A Python number as the second operand is added to every element, as its nearest bfloat16 value."""
    torch.manual_seed(42)
    ta, a = _operand((1, 1, 64, 128), DRAM, device)
    out = add(a, 1.5)
    assert tuple(out.shape) == (1, 1, 64, 128)
    expected = (ta.double() + 1.5).to(torch.bfloat16)
    assert_with_ulp(expected_result=expected, actual_result=ttnn.to_torch(out), ulp_threshold=1)
