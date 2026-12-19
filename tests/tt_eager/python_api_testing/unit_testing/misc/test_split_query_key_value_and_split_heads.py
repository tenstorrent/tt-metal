# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc


def _ref_split_heads(x, num_heads):
    batch, _, seq, hidden = x.shape
    head_dim = hidden // (3 * num_heads)
    q, k, v = torch.split(x, num_heads * head_dim, dim=-1)
    q = q.reshape(batch, seq, num_heads, head_dim).transpose(-3, -2)
    k = k.reshape(batch, seq, num_heads, head_dim).transpose(-3, -2).transpose(-2, -1)
    v = v.reshape(batch, seq, num_heads, head_dim).transpose(-3, -2)
    return q, k, v


@pytest.mark.parametrize("batch", [8])
@pytest.mark.parametrize("num_heads", [12, 16])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
def test_split_query_key_value_and_split_heads_interleaved(device, batch, num_heads, dtype):
    """Interleaved path: writer must loop out_c heads, not a hardcoded 16."""
    compute_grid_size = device.compute_with_storage_grid_size()
    if compute_grid_size.x < 8 or compute_grid_size.y < batch:
        pytest.skip(f"Grid size {compute_grid_size} is not supported")

    torch.manual_seed(1234)
    seq_len = 32 * min(12, compute_grid_size.x)
    head_dim = 64
    hidden = 3 * num_heads * head_dim
    torch_input = torch.randn(batch, 1, seq_len, hidden)

    xt = ttnn.from_torch(
        torch_input,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    q, k, v = ttnn.experimental.split_query_key_value_and_split_heads(
        xt,
        ttnn.CoreCoord(compute_grid_size.x, compute_grid_size.y),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        num_heads=num_heads,
    )

    assert list(q.padded_shape) == [batch, num_heads, seq_len, head_dim]
    assert list(k.padded_shape) == [batch, num_heads, head_dim, seq_len]
    assert list(v.padded_shape) == [batch, num_heads, seq_len, head_dim]

    ref_q, ref_k, ref_v = _ref_split_heads(torch_input, num_heads)
    for name, got, ref in (
        ("Q", ttnn.to_torch(q), ref_q),
        ("K", ttnn.to_torch(k), ref_k),
        ("V", ttnn.to_torch(v), ref_v),
    ):
        p, o = comp_pcc(got, ref)
        logger.info(f"{name} {o}")
        assert p, f"{name} mismatch with num_heads={num_heads}"


@pytest.mark.parametrize("head_dim", [72, 80, 96, 100])
def test_split_query_key_value_and_split_heads_rejects_unsupported_head_dim(device, head_dim, expect_error):
    """Head dims other than 64 must be rejected instead of returning silently corrupt values.

    The program factory hardcodes out_w = 64, so a wider head leaves every value past column
    64 of each head wrong (head_dim 96 corrupts 5,733,621 of 9,437,184 values).
    """
    compute_grid_size = device.compute_with_storage_grid_size()
    if compute_grid_size.x < 8:
        pytest.skip(f"Grid size {compute_grid_size.x} is not supported")

    torch.manual_seed(1234)
    batch = 8
    seq_len = 32 * min(12, compute_grid_size.x)
    num_heads = 12
    hidden = 3 * num_heads * head_dim

    torch_input = torch.randn(batch, 1, seq_len, hidden)
    xt = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    with expect_error(RuntimeError, "requires a per-head width of 64"):
        ttnn.experimental.split_query_key_value_and_split_heads(
            xt,
            ttnn.CoreCoord(compute_grid_size.x, compute_grid_size.y),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            num_heads=num_heads,
        )


@pytest.mark.parametrize("orientation", (ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR))
@pytest.mark.parametrize("core_x, core_y", ((1, 0), (0, 1)))
def test_split_query_key_value_and_split_heads_sharded_offset_grid(device, orientation, core_x, core_y):
    """Block-sharded split on a rectangle that does not start at (0, 0).

    The sharded factory is specialized for 2 heads per width core and a per-head width of 64,
    so this uses 4 heads on a 2-wide grid.
    """
    compute_grid_size = device.compute_with_storage_grid_size()
    if orientation == ttnn.ShardOrientation.ROW_MAJOR:
        cores_x, cores_y = 2, 1
    else:
        cores_x, cores_y = 1, 2
    if core_x + cores_x > compute_grid_size.x or core_y + cores_y > compute_grid_size.y:
        pytest.skip(
            f"Grid {compute_grid_size.x}x{compute_grid_size.y} cannot hold {cores_x}x{cores_y} at ({core_x}, {core_y})"
        )

    torch.manual_seed(1234)
    batch = 1
    seq_len = 64
    num_heads = 4
    head_dim = 64
    hidden = 3 * num_heads * head_dim
    torch_input = torch.randn(batch, 1, seq_len, hidden)

    shard_grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(
                ttnn.CoreCoord(core_x, core_y),
                ttnn.CoreCoord(core_x + cores_x - 1, core_y + cores_y - 1),
            )
        }
    )
    mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, [seq_len, hidden // 2], orientation),
    )
    xt = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mem_config,
    )
    # The sharded op lays the output out as one block of heads per core, which only a
    # HEIGHT_SHARDED spec can hold: inheriting the input's BLOCK_SHARDED layout gives
    # (batch * num_heads) / heads_per_core height shards on a single-row (or single-column) grid.
    q, k, v = ttnn.experimental.split_query_key_value_and_split_heads(
        xt,
        ttnn.CoreCoord(compute_grid_size.x, compute_grid_size.y),
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1),
        num_heads=num_heads,
    )

    # Each width core's chunk of the fused input holds its own [q | k | v] for its heads,
    # so regroup those chunks into a global [Q | K | V] before the plain head split.
    num_w_cores = 2
    chunks = [torch.split(c, c.shape[-1] // 3, dim=-1) for c in torch.split(torch_input, hidden // num_w_cores, dim=-1)]
    regrouped = torch.cat([torch.cat([c[i] for c in chunks], dim=-1) for i in range(3)], dim=-1)
    ref_q, ref_k, ref_v = _ref_split_heads(regrouped, num_heads)
    for name, got, ref in (
        ("Q", ttnn.to_torch(q), ref_q),
        ("K", ttnn.to_torch(k), ref_k),
        ("V", ttnn.to_torch(v), ref_v),
    ):
        passing, output_pcc = comp_pcc(got, ref)
        logger.info(f"{name} {output_pcc}")
        assert passing, f"{name} mismatch on offset grid ({core_x}, {core_y})"
