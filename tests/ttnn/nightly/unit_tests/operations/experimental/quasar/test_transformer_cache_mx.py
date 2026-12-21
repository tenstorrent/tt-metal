# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Paged cache, head split / concat, rotary and slice ops on MX (OCP microscaling) tensors on Quasar.

An MX tile carries one shared scale per 32-element block, so it can only be moved whole. The ops here fall in three
groups:
  * whole-tile movers that take MX natively (paged_fill_cache, nlp_concat_heads, nlp_create_qkv_heads without the K
    transpose, nlp_kv_cache_load_slice) and unpack -> math -> pack ops (paged_fused_update_cache, rotate_half,
    broadcast_to);
  * ops that run in bfloat16 and pack the result back to MX (split_query_key_value_and_split_heads, rotary_embedding,
    rotary_embedding_hf), or untilize MX to a bfloat16 row-major result (padded_slice);
  * ops that reject MX by name (the in-kernel K transpose, the sub-tile decode head ops).
"""

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.mx_test_utils import (
    check,
    mx_round_trip,
    pcc_floor,
    skip_unless_quasar,
    to_device,
)

DTYPES = [ttnn.mxfp8_e4m3, ttnn.mxint8, ttnn.mxfp4]


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


def _one_core_shard(core_x, shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(core_x, 0), ttnn.CoreCoord(core_x, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )


def _split_heads(fused, num_heads):
    # [B, 1, S, num_heads * D] -> [B, num_heads, S, D]
    batch, _, seq, width = fused.shape
    return fused.reshape(batch, seq, num_heads, width // num_heads).permute(0, 2, 1, 3)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


# ---- paged cache -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_paged_fill_cache_mx(device, dtype):
    # Raw tile copy: the input must already be in the cache dtype, and the filled block holds its tiles unchanged.
    torch.manual_seed(0)
    cache = torch.randn(4, 1, 32, 64)
    x = torch.randn(1, 1, 32, 64)
    page_table = torch.tensor([[2, 0, 1, 3]], dtype=torch.int32)

    cache_tt = to_device(device, cache, dtype)
    x_tt = to_device(device, x, dtype)
    page_table_tt = ttnn.from_torch(page_table, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.int32)

    ttnn.experimental.paged_fill_cache(cache_tt, x_tt, page_table_tt, batch_idx=0)
    assert cache_tt.dtype == dtype

    expected = mx_round_trip(cache, dtype)
    expected[2] = mx_round_trip(x, dtype)[0]
    check(expected, ttnn.to_torch(cache_tt), pcc_floor(dtype))


def test_paged_fill_cache_mx_rejects_bf16_input(device, expect_error):
    cache_tt = to_device(device, torch.randn(4, 1, 32, 64), ttnn.mxfp8_e4m3)
    x_tt = to_device(device, torch.randn(1, 1, 32, 64), ttnn.bfloat16)
    page_table_tt = ttnn.from_torch(
        torch.tensor([[2, 0, 1, 3]], dtype=torch.int32), device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.int32
    )
    with expect_error(RuntimeError, "must match cache tensor dtype"):
        ttnn.experimental.paged_fill_cache(cache_tt, x_tt, page_table_tt, batch_idx=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_paged_fused_update_cache_mx(device, dtype):
    # bfloat16 token rows written into two MX caches: the touched tile is unpacked, updated and packed back to MX.
    torch.manual_seed(0)
    update_idx = 5
    caches = [torch.randn(1, 1, 64, 64) for _ in range(2)]
    updates = [torch.randn(1, 1, 1, 64).bfloat16().float() for _ in range(2)]

    caches_tt = [to_device(device, cache, dtype) for cache in caches]
    inputs_tt = []
    for core, update in enumerate(updates):
        padded = torch.nn.functional.pad(update, (0, 0, 0, 31))
        update_tt = ttnn.Tensor(padded, ttnn.bfloat16).to(ttnn.TILE_LAYOUT)
        inputs_tt.append(update_tt.to(device, _one_core_shard(core, [32, 64])))

    ttnn.experimental.paged_fused_update_cache(
        caches_tt[0], inputs_tt[0], caches_tt[1], inputs_tt[1], update_idxs=[update_idx]
    )

    for cache, update, cache_tt in zip(caches, updates, caches_tt):
        assert cache_tt.dtype == dtype
        expected = mx_round_trip(cache, dtype)
        expected[0, 0, update_idx, :] = update[0, 0, 0, :]
        check(mx_round_trip(expected, dtype), ttnn.to_torch(cache_tt), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_nlp_kv_cache_load_slice_mx(device, dtype):
    # Whole-tile slice of the sequence dim into a height-sharded output.
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64)
    out = ttnn.experimental.nlp_kv_cache_load_slice(to_device(device, x, dtype), seq_len_start=32, seq_len_end=64)
    assert out.dtype == dtype
    check(mx_round_trip(x, dtype)[:, :, 32:64], ttnn.to_torch(out), pcc_floor(dtype))


# ---- head concat / split ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_nlp_concat_heads_mx(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 2, 32, 32)
    out = ttnn.experimental.nlp_concat_heads(to_device(device, x, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(x, dtype).permute(0, 2, 1, 3).reshape(1, 1, 32, 64)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_transformer_concatenate_heads_mx(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 2, 32, 32)
    out = ttnn.transformer.concatenate_heads(to_device(device, x, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(x, dtype).permute(0, 2, 1, 3).reshape(1, 32, 64)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_nlp_concat_heads_mx_rejects_sub_tile_head_dim(device, expect_error):
    # A head dim that is not a multiple of 32 takes the row-major fallback, which cannot return MX.
    x_tt = to_device(device, torch.randn(1, 2, 32, 16), ttnn.mxfp8_e4m3)
    with expect_error(RuntimeError, "nlp_concat_heads on an MX input"):
        ttnn.experimental.nlp_concat_heads(x_tt)


@pytest.mark.parametrize("dtype", DTYPES)
def test_nlp_create_qkv_heads_mx(device, dtype):
    # Fused [Q | K | V] with 2 heads of 32: every head is one whole tile column, moved as is.
    torch.manual_seed(0)
    x = torch.randn(1, 1, 32, 192)
    q, k, v = ttnn.experimental.nlp_create_qkv_heads(
        to_device(device, x, dtype), num_heads=2, num_kv_heads=2, transpose_k_heads=False
    )
    golden = mx_round_trip(x, dtype)
    for out, section in zip((q, k, v), torch.split(golden, 64, dim=-1)):
        assert out.dtype == dtype
        check(_split_heads(section, 2), ttnn.to_torch(out), pcc_floor(dtype))


def test_nlp_create_qkv_heads_mx_rejects_transpose_k(device, expect_error):
    x_tt = to_device(device, torch.randn(1, 1, 32, 192), ttnn.mxfp8_e4m3)
    with expect_error(RuntimeError, "transpose_k_heads=True is not supported for an MX input"):
        ttnn.experimental.nlp_create_qkv_heads(x_tt, num_heads=2, num_kv_heads=2, transpose_k_heads=True)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("transpose_key", [True, False])
def test_transformer_split_query_key_value_and_split_heads_mx(device, dtype, transpose_key):
    # Runs in bfloat16 (the K transpose reorders elements inside a tile) and packs each output back to MX.
    torch.manual_seed(0)
    x = torch.randn(1, 32, 192)
    q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(
        to_device(device, x, dtype), num_heads=2, transpose_key=transpose_key
    )
    q_ref, k_ref, v_ref = (
        _split_heads(section.unsqueeze(1), 2) for section in torch.split(mx_round_trip(x, dtype), 64, dim=-1)
    )
    if transpose_key:
        k_ref = k_ref.transpose(-2, -1)
    for out, ref in zip((q, k, v), (q_ref, k_ref, v_ref)):
        assert out.dtype == dtype
        check(mx_round_trip(ref, dtype), ttnn.to_torch(out), pcc_floor(dtype))


def test_nlp_create_qkv_heads_decode_rejects_mx(device, expect_error):
    x_tt = to_device(device, torch.randn(1, 1, 32, 192), ttnn.mxfp8_e4m3)
    with expect_error(RuntimeError, "nlp_create_qkv_heads_decode does not support MX inputs"):
        ttnn.experimental.nlp_create_qkv_heads_decode(x_tt, num_heads=2, num_kv_heads=2)


def test_nlp_concat_heads_decode_rejects_mx(device, expect_error):
    x_tt = to_device(device, torch.randn(1, 1, 32, 32), ttnn.mxfp8_e4m3)
    with expect_error(RuntimeError, "nlp_concat_heads_decode does not support MX inputs"):
        ttnn.experimental.nlp_concat_heads_decode(x_tt, num_heads=1)


# ---- rotary ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_rotate_half_mx(device, dtype):
    # One half is copied as whole tiles, the other is negated through the unpacker and packed back to MX.
    torch.manual_seed(0)
    x = torch.randn(1, 1, 32, 64)
    out = ttnn.experimental.rotate_half(to_device(device, x, dtype))
    assert out.dtype == dtype
    golden = mx_round_trip(_rotate_half(mx_round_trip(x, dtype)), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


# ---- broadcast / slice -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "input_shape, output_shape",
    [((1, 1, 1, 64), (1, 1, 32, 64)), ((1, 1, 32, 1), (1, 1, 32, 64)), ((1, 1, 1, 1), (1, 1, 32, 64))],
    ids=["row", "col", "scalar"],
)
def test_broadcast_to_mx(device, dtype, input_shape, output_shape):
    torch.manual_seed(0)
    x = torch.randn(input_shape)
    out = ttnn.experimental.broadcast_to(to_device(device, x, dtype), ttnn.Shape(output_shape))
    assert out.dtype == dtype
    golden = mx_round_trip(mx_round_trip(x, dtype).expand(output_shape), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))
