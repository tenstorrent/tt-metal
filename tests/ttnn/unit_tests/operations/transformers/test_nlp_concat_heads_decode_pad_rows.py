# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""nlp_concat_heads_decode must write exactly +0.0 into the pad rows [batch, 32) of every output tile.

Decode matmuls consume this output as in0 with all 32 tile rows; stale L1 in the pad rows costs
matmul energy (and could carry NaN/Inf). The test preallocates the output tensor filled with garbage
(large values, NaN, Inf, -0.0), runs the op into it, and checks:
  * rows >= batch are exactly +0.0 (bit pattern 0, so not -0.0),
  * rows < batch are bit-identical to the reference concat of the input heads.
Both program factories are covered: the regular one (input shard grid is a single rectangle at
logical (0, 0) and no sub_core_grids) and the subcoregrid one (sub_core_grids given).
"""

import pytest
import torch

import ttnn

TILE_ROWS = 32


def _rect_grid(batch, grid_size):
    # A single rectangle of `batch` cores anchored at (0, 0), so the op picks the regular factory.
    for w in range(min(8, grid_size.x), 0, -1):
        if batch % w == 0 and batch // w <= grid_size.y:
            return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(w - 1, batch // w - 1))})
    pytest.skip(f"no rectangular grid for batch={batch}")


def _garbage(shape, torch_dtype):
    g = torch.randn(shape, dtype=torch.float32) * 1e4
    g[..., ::7] = float("nan")
    g[..., 3::11] = float("inf")
    g[..., 5::13] = -0.0
    return g.to(torch_dtype)


def _to_bits(t):
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


def _run(device, batch, n_heads, padded_heads, head_dim, dtype, use_subcoregrids):
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    grid_size = device.compute_with_storage_grid_size()

    if use_subcoregrids:
        in_grid = ttnn.num_cores_to_corerangeset(batch, grid_size, True)
        sub_core_grids = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1))}
        )
    else:
        in_grid = _rect_grid(batch, grid_size)
        sub_core_grids = None

    in_mem_cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(in_grid, [padded_heads, head_dim], ttnn.ShardOrientation.ROW_MAJOR),
    )

    torch_in = torch.randn(1, batch, padded_heads, head_dim, dtype=torch.float32).to(torch_dtype)
    tt_in = ttnn.from_torch(torch_in, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mem_cfg)

    # First call only to learn the output spec (shape + width-sharded memory config).
    probe = ttnn.experimental.nlp_concat_heads_decode(tt_in, num_heads=n_heads, sub_core_grids=sub_core_grids)
    out_shape = list(probe.shape)
    out_mem_cfg = probe.memory_config()
    ttnn.deallocate(probe)
    assert out_shape == [1, 1, TILE_ROWS, n_heads * head_dim]

    expected_valid = torch_in[:, :, :n_heads].reshape(1, 1, batch, n_heads * head_dim)

    for _ in range(2):  # second iteration hits the program cache with a new output buffer
        out = ttnn.from_torch(
            _garbage(out_shape, torch_dtype),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=out_mem_cfg,
        )
        ttnn.experimental.nlp_concat_heads_decode(
            tt_in, num_heads=n_heads, output_tensor=out, sub_core_grids=sub_core_grids
        )
        result = ttnn.to_torch(out)
        assert result.dtype == torch_dtype

        valid = result[:, :, :batch, :]
        pad = result[:, :, batch:, :]
        assert torch.equal(_to_bits(valid), _to_bits(expected_valid.contiguous())), "valid rows changed"
        if batch < TILE_ROWS:
            assert torch.all(_to_bits(pad.contiguous()) == 0), (
                f"pad rows not +0.0: {int((_to_bits(pad.contiguous()) != 0).sum())} nonzero elements, "
                f"rows {sorted(set((_to_bits(pad.contiguous()) != 0).nonzero()[:, 2].add(batch).tolist()))}"
            )
        ttnn.deallocate(out)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("batch", [1, 5, 8, 16, 20, 24, 32])
@pytest.mark.parametrize("n_heads, padded_heads, head_dim", [(32, 32, 128), (8, 32, 128), (8, 64, 64)])
def test_nlp_concat_heads_decode_pad_rows_zero(device, batch, n_heads, padded_heads, head_dim, dtype):
    torch.manual_seed(0)
    _run(device, batch, n_heads, padded_heads, head_dim, dtype, use_subcoregrids=False)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("batch", [1, 7, 15, 16, 17, 31, 32])
@pytest.mark.parametrize("n_heads, padded_heads, head_dim", [(32, 32, 128), (8, 32, 128)])
def test_nlp_concat_heads_decode_subcoregrids_pad_rows_zero(device, batch, n_heads, padded_heads, head_dim, dtype):
    torch.manual_seed(0)
    _run(device, batch, n_heads, padded_heads, head_dim, dtype, use_subcoregrids=True)
