# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.fold(channels_first=True): an NCHW bfloat16 TILE tensor into the collapsed NHWC fold [1, 1, N*H/2*W/2, 4C]
in TILE, in one program; against torch, bit for bit (it only moves data), with the tile padding (columns 4C..31) zero,
into DRAM interleaved and into height-sharded L1 (the stem convolution's input as ttnn.conv2d takes it)."""

import pytest
import torch

import ttnn


def fold_reference(x, s=2):
    # fold's NHWC space-to-depth (channel (dh * s + dw) * C + c) of the NCHW input, collapsed to [1, 1, rows, s*s*C]
    n, c, h, w = x.shape
    y = x.permute(0, 2, 3, 1).reshape(n, h // s, s, w // s, s, c).permute(0, 1, 3, 2, 4, 5)
    return y.reshape(1, 1, n * (h // s) * (w // s), s * s * c)


def height_sharded(device, rows_per_shard, num_cores):
    grid = device.compute_with_storage_grid_size()
    cores = ttnn.num_cores_to_corerangeset(num_cores, grid, True)
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [rows_per_shard, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )


def run_fold(device, shape, memory_config, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.bfloat16) * 4
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.fold(tx, 2, 2, collapse_output=True, channels_first=True, override_memory_config=memory_config)
    ref = fold_reference(x)
    assert list(out.shape) == list(ref.shape)
    assert out.layout == ttnn.TILE_LAYOUT and out.dtype == ttnn.bfloat16
    got = ttnn.to_torch(out)
    assert torch.equal(got, ref), f"{(got != ref).sum()} of {ref.numel()} elements differ"
    padded = out.cpu().to_torch_with_padded_shape()
    assert padded.shape[-1] == 32
    assert torch.count_nonzero(padded[..., ref.shape[-1]:]) == 0, "tile padding columns are not zero"
    return out


@pytest.mark.parametrize(
    "shape",
    [
        (1, 3, 32, 32),
        (2, 3, 64, 64),
        (1, 3, 64, 96),
        (3, 2, 96, 32),
        (1, 1, 32, 64),
        (1, 4, 32, 32),
        (16, 3, 224, 224),  # ResNet-50, batch 16
        (1, 3, 512, 1024),  # Panoptic-DeepLab
    ],
)
def test_fold_channels_first_dram(device, shape):
    run_fold(device, shape, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize(
    "shape, rows_per_shard, num_cores",
    [
        ((16, 3, 224, 224), 2048, 98),  # the stem convolution's grid: 6272 tiles over 98 cores
        ((1, 3, 512, 1024), 1344, 98),  # uneven: the last shard partly used
        ((2, 3, 64, 64), 64, 32),
        ((1, 3, 64, 96), 96, 16),  # a shard boundary inside an h row
        ((1, 4, 64, 64), 32, 32),
    ],
)
def test_fold_channels_first_height_sharded(device, shape, rows_per_shard, num_cores):
    mc = height_sharded(device, rows_per_shard, num_cores)
    out = run_fold(device, shape, mc)
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert list(out.memory_config().shard_spec.shape) == [rows_per_shard, 32]


def test_fold_channels_first_program_cache(device):
    # the cached program re-applies the new tensors' addresses
    for seed in range(3):
        run_fold(device, (2, 3, 64, 64), height_sharded(device, 64, 32), seed=seed)
        run_fold(device, (2, 3, 64, 64), ttnn.DRAM_MEMORY_CONFIG, seed=seed)


def test_fold_channels_first_rejects(device):
    x = ttnn.from_torch(torch.randn(1, 3, 32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(RuntimeError):
        ttnn.fold(x, 2, 2, collapse_output=False, channels_first=True)  # needs the collapsed output
    y = ttnn.from_torch(torch.randn(1, 5, 32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(RuntimeError):
        ttnn.fold(y, 2, 2, collapse_output=True, channels_first=True)  # 4 * C > 16
