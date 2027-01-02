# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import torch
import ttnn


@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat8_b, ttnn.bfloat4_b],
    ids=["bfp8", "bfp4"],
)
@pytest.mark.parametrize(
    "base_shape, transpose",
    [
        ((2048, 4096), True),
        ((64, 1024), True),
        ((2048, 4096), False),
    ],
    ids=["large-transposed", "small-transposed-control", "large-contiguous-control"],
)
def test_from_torch_bfp_packing_matches_contiguous_bf16(dtype, base_shape, transpose):
    generator = torch.Generator(device="cpu").manual_seed(731)
    base = torch.randn(base_shape, dtype=torch.bfloat16, generator=generator)
    source = base.transpose(-2, -1) if transpose else base
    plain_input = source.contiguous().clone()

    if base_shape == (2048, 4096) and transpose:
        assert source.numel() == 8 * 1024 * 1024
        assert source.dtype == torch.bfloat16
        assert source.device.type == "cpu"
        assert source.data_ptr() % 2 == 0
        assert source.stride(-2) == 1
        assert source.stride(-1) == source.shape[-2]
        assert source.shape[-2] % 32 == 0 and source.shape[-1] % 32 == 0

    packed = ttnn.from_torch(source, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    plain = ttnn.from_torch(plain_input, dtype=dtype, layout=ttnn.TILE_LAYOUT)

    packed_bytes = np.from_dlpack(packed.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))).view(np.uint8)
    plain_bytes = np.from_dlpack(plain.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))).view(np.uint8)
    np.testing.assert_array_equal(packed_bytes, plain_bytes)


@pytest.mark.parametrize("transpose", [False, True])
def test_from_torch_large_bool_to_sharded_bfp(transpose):
    # A sharded block-float output goes through a BFLOAT16 host buffer, so a large bool input reaches the
    # transposed-weights check and has to fall back to the plain copy.
    generator = torch.Generator(device="cpu").manual_seed(731)
    source = torch.randint(0, 2, (2048, 4096), generator=generator).bool()
    if transpose:
        source = source.transpose(-2, -1)
    height, width = source.shape
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))])
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (height // 8, width), ttnn.ShardOrientation.ROW_MAJOR),
    )
    packed = ttnn.from_torch(source, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
    assert torch.equal(ttnn.to_torch(packed).bool(), source)
