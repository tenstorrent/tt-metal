# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""max_pool2d against torch.nn.functional.max_pool2d on the calls ResNet-50 and YOLOv8 make, under both
accumulators, and the malformed calls the op refuses."""

import pytest
import torch
import ttnn

from ttnn.operations.generated.max_pool2d import default_compute_kernel_config, max_pool2d

RESNET_POOL = ([3, 3], [2, 2], [1, 1])  # kernel_size, stride, padding of ResNet-50's pool
SPPF_POOL = ([5, 5], [1, 1], [2, 2])  # and of the three pools in a row of YOLOv8's SPPF block

TILE, ROW_MAJOR = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
HEIGHT, WIDTH, BLOCK = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK

# (N, H, W, C, the pool, layout, placement). The tensor is [1, 1, N*H*W, C], bfloat16. A placement is "DRAM" or "L1"
# (interleaved), or (strategy, shard shape, cores): height and width shards on that many cores, block shards on a
# rectangle of (across, down) cores.
MODEL_CALLS = {
    # ResNet-50's pool after its first convolution, on a batch of 16: tiles, height-sharded over 32 clusters.
    "resnet50_batch16": (16, 112, 112, 64, RESNET_POOL, TILE, (HEIGHT, [6272, 64], 32)),
    # The same pool as ResNet-50's op tests call it, 32 x 32 images: one shard on one core, and two shards.
    "resnet50_one_shard": (1, 32, 32, 64, RESNET_POOL, TILE, (HEIGHT, [1024, 64], 1)),
    "resnet50_two_shards_c32": (1, 32, 32, 32, RESNET_POOL, TILE, (HEIGHT, [512, 32], 2)),
    "resnet50_two_shards_c64": (1, 32, 32, 64, RESNET_POOL, TILE, (HEIGHT, [512, 64], 2)),
    "resnet50_two_shards_c128": (1, 32, 32, 128, RESNET_POOL, TILE, (HEIGHT, [512, 128], 2)),
    # YOLOv8l's SPPF block at 640 pixels: the first pool on the convolution's result interleaved in L1, the second
    # and the third each on the block-sharded result of the pool before it.
    "yolov8l_sppf_l1": (1, 20, 20, 256, SPPF_POOL, ROW_MAJOR, "L1"),
    "yolov8l_sppf_blocks": (1, 20, 20, 256, SPPF_POOL, ROW_MAJOR, (BLOCK, [100, 32], (8, 4))),
    # The SPPF pool as YOLOv8's op tests call it: on a tensor uploaded to DRAM, and on a small grid interleaved in
    # L1 and width-sharded on two cores.
    "yolov8_sppf_dram": (1, 20, 20, 256, SPPF_POOL, ROW_MAJOR, "DRAM"),
    "yolov8_sppf_small_l1": (1, 8, 8, 64, SPPF_POOL, ROW_MAJOR, "L1"),
    "yolov8_sppf_small_width": (1, 8, 8, 64, SPPF_POOL, ROW_MAJOR, (WIDTH, [64, 32], 2)),
}

# Calls of no model: a small image in tiles, and a window of 225 elements.
OTHER_CALLS = {
    "small_tile_dram": (1, 8, 8, 32, RESNET_POOL, TILE, "DRAM"),
    "window_15x15_l1": (1, 16, 16, 64, ([15, 15], [2, 2], [7, 7]), ROW_MAJOR, "L1"),
}


def _memory_config(placement, device):
    """The memory config of a placement; the test is skipped on a device with fewer cores than its shards need."""
    if placement == "DRAM":
        return ttnn.DRAM_MEMORY_CONFIG
    if placement == "L1":
        return ttnn.L1_MEMORY_CONFIG
    strategy, shard_shape, cores = placement
    grid = device.compute_with_storage_grid_size()
    if strategy == BLOCK:
        across, down = cores
        if across > grid.x or down > grid.y:
            pytest.skip(f"the call is made on a grid of at least {across} x {down} cores")
        core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})
    else:
        if cores > grid.x * grid.y:
            pytest.skip(f"the call is made on at least {cores} cores")
        core_grid = ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True)
    return ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=core_grid,
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _images(n, h, w, c, layout, placement, device, distribution="normal", seed=42):
    """N random images as torch holds them after rounding to bfloat16, [1, 1, N*H*W, C], and the same on the device."""
    torch.manual_seed(seed)
    draw = torch.randn if distribution == "normal" else torch.rand
    x = draw(1, 1, n * h * w, c, dtype=torch.float32).to(torch.bfloat16)
    config = _memory_config(placement, device)
    return x, ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=config)


def _reference(x, n, h, w, c, kernel_size, stride, padding):
    """torch's max pooling of the images, which it takes as [N, C, H, W], as [1, 1, N*H_out*W_out, C]."""
    images = x.float().reshape(n, h, w, c).permute(0, 3, 1, 2)
    pooled = torch.nn.functional.max_pool2d(images, tuple(kernel_size), tuple(stride), tuple(padding))
    return pooled.permute(0, 2, 3, 1).reshape(1, 1, -1, c)


def _check_values(out, expected):
    # A maximum is one of the input's elements: every element of the result is exact.
    got = ttnn.to_torch(out).float()
    assert tuple(got.shape) == tuple(expected.shape)
    assert torch.equal(got, expected), f"{(got != expected).sum().item()} of {expected.numel()} elements differ"


@pytest.mark.parametrize("call", [*MODEL_CALLS.values(), *OTHER_CALLS.values()], ids=[*MODEL_CALLS, *OTHER_CALLS])
def test_max_pool2d_matches_torch(device, call):
    n, h, w, c, (kernel_size, stride, padding), layout, placement = call
    x, t = _images(n, h, w, c, layout, placement, device)
    expected = _reference(x, n, h, w, c, kernel_size, stride, padding)

    # The models pass these nine arguments, each by keyword, and no other.
    out = max_pool2d(
        input_tensor=t,
        batch_size=n,
        input_h=h,
        input_w=w,
        channels=c,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=[1, 1],
    )

    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    # The result is sharded in L1: like a sharded input and on its cores, and by the op's choice for an
    # interleaved one.
    result, given = out.memory_config(), t.memory_config()
    assert out.is_sharded() and result.buffer_type == ttnn.BufferType.L1
    if t.is_sharded():
        assert result.memory_layout == given.memory_layout
        assert result.shard_spec.grid == given.shard_spec.grid
    _check_values(out, expected)
    assert t.is_allocated()  # the input is freed only when the caller asks for it


@pytest.mark.parametrize("distribution", ["normal", "uniform"])
@pytest.mark.parametrize("fp32_dest_acc_en", [True, False], ids=["fp32_acc", "bf16_acc"])
@pytest.mark.parametrize(
    "call",
    ["small_tile_dram", "resnet50_two_shards_c64", "yolov8_sppf_dram", "window_15x15_l1"],
)
def test_max_pool2d_exact_under_both_accumulators(device, call, fp32_dest_acc_en, distribution):
    """A maximum of bfloat16 values is exact in a 32-bit and in a 16-bit accumulator, on values of both signs and on
    values in [0, 1)."""
    n, h, w, c, (kernel_size, stride, padding), layout, placement = {**MODEL_CALLS, **OTHER_CALLS}[call]
    x, t = _images(n, h, w, c, layout, placement, device, distribution, seed=1234)
    config = default_compute_kernel_config()
    config.fp32_dest_acc_en = fp32_dest_acc_en

    out = max_pool2d(t, n, h, w, c, kernel_size, stride, padding, [1, 1], compute_kernel_config=config)

    _check_values(out, _reference(x, n, h, w, c, kernel_size, stride, padding))


def test_max_pool2d_refuses_malformed_calls(device, expect_error):
    _, t = _images(1, 8, 8, 32, TILE, "DRAM", device)
    with expect_error(ValueError, "exceeds half the kernel"):
        max_pool2d(t, 1, 8, 8, 32, [3, 3], [2, 2], [2, 2], [1, 1])
    with expect_error(ValueError, "is none of the four forms"):
        max_pool2d(t, 1, 4, 8, 32, [3, 3], [2, 2], [1, 1], [1, 1])
    with expect_error(ValueError, "does not fit the padded 8x8 image"):
        max_pool2d(t, 1, 8, 8, 32, [11, 11], [1, 1], [1, 1], [1, 1])
    with expect_error(ValueError, "padding must be two or four ints"):
        max_pool2d(t, 1, 8, 8, 32, [3, 3], [2, 2], [1, 1, 1], [1, 1])
    with expect_error(ValueError, "stride must be at least 1"):
        max_pool2d(t, 1, 8, 8, 32, [3, 3], [0, 2], [1, 1], [1, 1])
    with expect_error(ValueError, "return_indices=True is not served"):
        max_pool2d(t, 1, 8, 8, 32, [3, 3], [2, 2], [1, 1], [1, 1], return_indices=True)
    with expect_error(ValueError, "only a row-major result is served"):
        max_pool2d(t, 1, 8, 8, 32, [3, 3], [2, 2], [1, 1], [1, 1], output_layout=ttnn.TILE_LAYOUT)
    with expect_error(ValueError, "applied_shard_scheme must be a sharded layout"):
        max_pool2d(
            t, 1, 8, 8, 32, [3, 3], [2, 2], [1, 1], [1, 1], applied_shard_scheme=ttnn.TensorMemoryLayout.INTERLEAVED
        )
