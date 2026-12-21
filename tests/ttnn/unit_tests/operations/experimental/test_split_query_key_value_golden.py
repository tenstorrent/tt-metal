# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


def _split_reference(x, num_heads):
    batch_size, _, sequence_size, hidden_size = x.shape
    head_dim = hidden_size // (3 * num_heads)
    q, k, v = torch.split(x, num_heads * head_dim, dim=-1)
    q = q.reshape(batch_size, sequence_size, num_heads, head_dim).transpose(-3, -2)
    k = k.reshape(batch_size, sequence_size, num_heads, head_dim).transpose(-3, -2).transpose(-2, -1)
    v = v.reshape(batch_size, sequence_size, num_heads, head_dim).transpose(-3, -2)
    return q, k, v


def test_experimental_split_query_key_value_and_split_heads_golden():
    torch.manual_seed(0)
    batch, seq_len, num_heads, head_dim = 8, 32, 4, 64
    x = torch.randn(batch, 1, seq_len, 3 * num_heads * head_dim)
    golden = ttnn.get_golden_function(ttnn.experimental.split_query_key_value_and_split_heads)
    q, k, v = golden(x, ttnn.CoreCoord(8, 8), num_heads=num_heads)
    ref_q, ref_k, ref_v = _split_reference(x, num_heads)
    torch.testing.assert_close(q, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(k, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(v, ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("seq_len", [64, 33])
def test_experimental_split_query_key_value_and_split_heads_sharded_comparison(device, seq_len, tmp_path, monkeypatch):
    padded_seq_len, num_heads, head_dim, pad_value = 64, 4, 64, 2.0
    torch.manual_seed(0)
    x = torch.randn(1, 1, seq_len, 3 * num_heads * head_dim, dtype=torch.bfloat16)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    input_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [padded_seq_len, x.shape[-1] // 2], ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_input = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        pad_value=pad_value,
        device=device,
        memory_config=input_memory_config,
    )
    compute_grid = device.compute_with_storage_grid_size()
    global_goldens = {}
    monkeypatch.setattr(ttnn.decorators, "TENSOR_ID_TO_GLOBAL_LEVEL_GOLDEN_TENSOR", global_goldens)
    with (
        ttnn.manage_config("enable_comparison_mode", True),
        ttnn.manage_config("comparison_mode_should_raise_exception", True),
        ttnn.manage_config("root_report_path", tmp_path),
        ttnn.manage_config("report_name", "qkv_comparison"),
    ):
        q, k, v = ttnn.experimental.split_query_key_value_and_split_heads(
            tt_input,
            ttnn.CoreCoord(compute_grid.x, compute_grid.y),
            memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1),
            num_heads=num_heads,
        )
    for tensor, seq_dim in ((q, -2), (k, -1), (v, -2)):
        golden = global_goldens[tensor.tensor_id]
        assert tensor.shape[seq_dim] == golden.shape[seq_dim] == padded_seq_len
        padding = golden.narrow(seq_dim, seq_len, padded_seq_len - seq_len)
        torch.testing.assert_close(padding, torch.full_like(padding, pad_value), rtol=0, atol=0)
