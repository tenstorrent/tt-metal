# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Asymmetric padding and the forms of the input tensor other than [1, 1, N*H*W, C], each in both layouts and every
input placement:

- asymmetric padding: the kernels use only top / left (the sizes come from `pooled_hw`), right padding beyond half
  the kernel is legal, and with `ceil_mode`;
- `[N, H, W, C]` / `[H, W, C]`: row-major the flattened pages; tiled, each image row (W, C) tiled on its own
  (`Plan.row_pitch`), also height-, width- and block-sharded (physical rows of the padded shape);
- `[H, W]`: one channel, a position is one element of the input's page grid, copied by the reader hart from the
  staged band (`Plan.hw`); a sharded `[H, W]` input is split by the op and its result sharded the input's way.

Plus an all-negative input with asymmetric padding (a padded position must never win) and one session that runs the
`[H, W]` path (the hart's element copies) after another program and before a tt-metal one.
"""

import math

import pytest
import torch
import ttnn

from ttnn.operations.generated.max_pool2d import max_pool2d
from ttnn.operations.generated.max_pool2d.axes import padding4, pooled_hw

# name: (form, N, H, W, C, kernel_size, stride, padding, ceil_mode)
CALLS = {
    "asym_below_right": ("flattened", 1, 16, 16, 32, (3, 3), (2, 2), (0, 1, 0, 1), False),
    "asym_ttmetal": ("flattened", 1, 16, 16, 32, (9, 9), (1, 1), (1, 4, 3, 2), False),
    "asym_right_beyond_half": ("flattened", 1, 8, 8, 32, (3, 3), (1, 1), (1, 1, 1, 2), False),
    "asym_ceil_batched": ("flattened", 2, 8, 8, 24, (5, 5), (2, 2), (2, 1, 0, 2), True),
    "nhwc": ("nhwc", 1, 16, 16, 32, (3, 3), (2, 2), (1, 1), False),
    "nhwc_batched": ("nhwc", 2, 8, 8, 64, (3, 3), (1, 1), (1, 1), False),
    "nhwc_c24": ("nhwc", 1, 16, 16, 24, (2, 2), (2, 2), (0, 0), False),
    "hwc": ("hwc", 1, 16, 16, 32, (3, 3), (2, 2), (1, 1), False),
    "hwc_20x20x40": ("hwc", 1, 20, 20, 40, (5, 5), (1, 1), (2, 2), False),
    "hw": ("hw", 1, 16, 16, 1, (3, 3), (2, 2), (1, 1), False),
    "hw_112": ("hw", 1, 112, 112, 1, (3, 3), (2, 2), (0, 0), False),
}

PLACEMENTS = ["DRAM", "L1", "L1-height", "L1-width", "L1-block"]
LAYOUTS = {"tile": ttnn.TILE_LAYOUT, "rm": ttnn.ROW_MAJOR_LAYOUT}


def _form_shape(form, n, h, w, c):
    """The shape of the tensor that holds N images of H x W positions with C channels in `form`."""
    return {"flattened": (1, 1, n * h * w, c), "nhwc": (n, h, w, c), "hwc": (h, w, c), "hw": (h, w)}[form]


def _reference(x, n, h, w, c, kernel_size, stride, padding, dilation, ceil_mode=False):
    """The pooled images in float64, as [1, 1, N*H_out*W_out, C]: torch's max pooling of the images as [N, C, H, W],
    extended with minus infinity by the padding and by whatever `ceil_mode` adds below and to the right (torch itself
    takes one padding for both sides)."""
    images = x.double().reshape(n, h, w, c).permute(0, 3, 1, 2)
    top, bottom, left, right = padding4(padding)
    out_h, out_w = pooled_hw(h, w, kernel_size, stride, padding, dilation, ceil_mode)
    # Every window of the output must fit: the last may reach beyond the padding the caller gave.
    below = max(bottom, (out_h - 1) * stride[0] + dilation[0] * (kernel_size[0] - 1) + 1 - h - top)
    beside = max(right, (out_w - 1) * stride[1] + dilation[1] * (kernel_size[1] - 1) + 1 - w - left)
    extended = torch.nn.functional.pad(images, (left, beside, top, below), value=float("-inf"))
    pooled = torch.nn.functional.max_pool2d(
        extended, tuple(kernel_size), stride=tuple(stride), dilation=tuple(dilation)
    )[:, :, :out_h, :out_w]
    return pooled.permute(0, 2, 3, 1).reshape(1, 1, n * out_h * out_w, c)


def _memory_config(placement, shape, layout, device):
    """The memory config of a tensor of `shape` and `layout` placed "DRAM" or "L1" (interleaved) or sharded in L1.

    A sharded tensor is sized as tt-metal's model tests size one: every dimension but the last is flattened into
    rows; the rows (height and block shards) and the columns (width and block shards) are dealt evenly to the largest
    number of cores the device has that divides them, block shards on a rectangle of cores from the grid's corner. In
    tile layout the shape is the padded one and a shard holds whole tiles."""
    if placement in ("DRAM", "L1"):
        return ttnn.DRAM_MEMORY_CONFIG if placement == "DRAM" else ttnn.L1_MEMORY_CONFIG
    scheme = placement.split("-")[1]
    grid = device.compute_with_storage_grid_size()
    dims = [1] * (2 - len(shape)) + list(shape)
    step = 1
    if layout == ttnn.TILE_LAYOUT:
        dims, step = dims[:-2] + [-(-dims[-2] // 32) * 32, -(-dims[-1] // 32) * 32], 32
    rows, width = math.prod(dims[:-1]), dims[-1]

    def dealt(size, cores):
        """The largest number of cores, at most `cores`, that shares `size` evenly, in whole tiles in tile layout."""
        return next(n for n in range(max(1, min(cores, size)), 0, -1) if size % n == 0 and (size // n) % step == 0)

    if scheme == "block":
        across, down = dealt(width, grid.x), dealt(rows, grid.y)
        core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})
        shard, strategy = (rows // down, width // across), ttnn.ShardStrategy.BLOCK
    elif scheme == "height":
        count = dealt(rows, grid.x * grid.y)
        core_grid = ttnn.num_cores_to_corerangeset(count, grid, row_wise=True)
        shard, strategy = (rows // count, width), ttnn.ShardStrategy.HEIGHT
    else:
        count = dealt(width, grid.x * grid.y)
        core_grid = ttnn.num_cores_to_corerangeset(count, grid, row_wise=True)
        shard, strategy = (rows, width // count), ttnn.ShardStrategy.WIDTH
    return ttnn.create_sharded_memory_config(
        shape=shard,
        core_grid=core_grid,
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("layout", list(LAYOUTS), ids=list(LAYOUTS))
@pytest.mark.parametrize("call", list(CALLS), ids=list(CALLS))
def test_forms_and_asymmetric_padding(device, call, layout, placement):
    form, n, h, w, c, k, s, p, ceil_mode = CALLS[call]
    torch.manual_seed(42)
    shape = _form_shape(form, n, h, w, c)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    expected = _reference(x, n, h, w, c, k, s, p, (1, 1), ceil_mode)
    config = _memory_config(placement, shape, LAYOUTS[layout], device)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=LAYOUTS[layout], device=device, memory_config=config)

    out = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1), ceil_mode)

    # The result is [1, 1, N*H_out*W_out, C] for every form, bfloat16 and row-major, each element exact.
    assert tuple(out.shape) == tuple(expected.shape)
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.ROW_MAJOR_LAYOUT
    got = ttnn.to_torch(out).double()
    assert torch.equal(got, expected), f"{(got != expected).sum().item()} of {expected.numel()} elements differ"
    # It is sharded in L1: the input's way for a sharded input, the op's choice for an interleaved one.
    result = out.memory_config()
    assert out.is_sharded() and result.buffer_type == ttnn.BufferType.L1
    if tx.is_sharded():
        assert result.memory_layout == tx.memory_config().memory_layout
    assert tx.is_allocated()


def test_all_negative_asymmetric(device):
    """Uniform (-1, 0]: a padded position must never win, with padding that differs side by side."""
    torch.manual_seed(42)
    n, h, w, c, k, s, p = 1, 16, 16, 32, (9, 9), (1, 1), (1, 4, 3, 2)
    x = -torch.rand(1, 1, n * h * w, c).to(torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(max_pool2d(tx, n, h, w, c, k, s, p, (1, 1))).double()
    expected = _reference(x, n, h, w, c, k, s, p, (1, 1))
    assert got.shape == expected.shape and torch.equal(got, expected)


def test_hw_form_between_programs(device):
    """One session: a tt-metal program, the [H, W] form (the reader hart's element copies, tiled) into DRAM pages,
    `to_layout` on its result (a tt-metal program after the op), then the row-major [H, W] form height-sharded:
    every program sees the device as it expects."""
    torch.manual_seed(7)
    h, w, k, s, p = 16, 16, (3, 3), (2, 2), (1, 1)
    x = torch.randn(h, w).to(torch.bfloat16)
    expected = _reference(x, 1, h, w, 1, k, s, p, (1, 1))
    warm = ttnn.to_layout(ttnn.from_torch(x, dtype=ttnn.bfloat16, device=device), ttnn.TILE_LAYOUT)
    first = max_pool2d(warm, 1, h, w, 1, k, s, p, (1, 1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    after = ttnn.to_layout(first, ttnn.TILE_LAYOUT)
    assert torch.equal(ttnn.to_torch(after).double().reshape(expected.shape), expected)
    mem = ttnn.create_sharded_memory_config(
        shape=(4, w),
        core_grid=ttnn.num_cores_to_corerangeset(4, device.compute_with_storage_grid_size(), True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem)
    second = max_pool2d(tx, 1, h, w, 1, k, s, p, (1, 1))
    assert second.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert torch.equal(ttnn.to_torch(second).double(), expected)
