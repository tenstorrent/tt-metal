# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Fast post-commit tests for SDPA decode with a representative subset of parametrizations.
"""

import random

import torch
import numpy as np
import pytest
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc

from tests.ttnn.unit_tests.operations.sdpa.sdpa_test_utils import (
    num_to_corerange,
    run_test_sdpa_decode_single_iter,
    run_test_sdpa_decode_multi_pos,
    run_test_sdpa_decode_paged_attention,
    run_test_sdpa_decode_broadcast_mask_batch,
)


@pytest.fixture(scope="function")
def reset_seeds():
    torch.manual_seed(213919)
    np.random.seed(213919)
    random.seed(213919)
    yield


def test_sdpa_decode_fp32_half_sync_cross_core_reduction(device):
    """#56171: merging two KV chunks used five DST slots, but FP32 half-sync has four."""
    torch.manual_seed(0)
    heads, kv_heads, head_dim, cache = 8, 2, 128, 128
    q = torch.randn(1, 1, heads, head_dim)
    k = torch.randn(1, kv_heads, cache, head_dim)
    v = torch.randn(1, kv_heads, cache, head_dim)
    tq, tk, tv = (ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (q, k, v))
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(2, 2),
        q_chunk_size=32,
        k_chunk_size=32,
        max_cores_per_head_batch=2,  # Two cores per KV head force cross-core correction at position 32.
        exp_approx_mode=False,
    )
    compute_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
        dst_full_sync_en=False,
    )
    # Position 31 stays within one chunk; position 32 activates the second core
    # and previously corrupted the result in the fused softmax correction.
    for cur_pos in (31, 32):
        out = ttnn.transformer.scaled_dot_product_attention_decode(
            tq,
            tk,
            tv,
            cur_pos=[cur_pos],
            is_causal=True,
            program_config=program_config,
            compute_kernel_config=compute_config,
        )
        valid_k = k[:, :, : cur_pos + 1].repeat_interleave(heads // kv_heads, dim=1)
        valid_v = v[:, :, : cur_pos + 1].repeat_interleave(heads // kv_heads, dim=1)
        ref = torch.nn.functional.scaled_dot_product_attention(q.permute(0, 2, 1, 3), valid_k, valid_v)
        actual = ttnn.to_torch(out)[:, :, :heads]
        assert_with_pcc(ref.permute(0, 2, 1, 3), actual, 0.999)
        ttnn.deallocate(out)


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat16],
    ],
    ids=[
        "kv_bfp8",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size, single_iter, cur_pos_tensor",
    (
        [8, 8, 1, 32768, 128, (8, 6), True, False],  # Llama2-70B
        [4, 32, 8, 8192, 128, (8, 8), True, True],  # llama 3.1 8b
    ),
)
@pytest.mark.timeout(120)
def test_sdpa_decode(device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, single_iter, cur_pos_tensor):
    if nkv > 1 and q_dtype != ttnn.bfloat16:
        pytest.skip("nkv > 1 requires q_dtype to be bfloat16")

    if single_iter:
        run_test_sdpa_decode_single_iter(
            device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, cur_pos_tensor, sharded_in=False, sharded_out=False
        )
    else:
        run_test_sdpa_decode_multi_pos(
            device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, cur_pos_tensor, sharded_in=False, sharded_out=False
        )


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat16],
    ],
    ids=[
        "kv_bfp8",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size, cur_pos_tensor",
    ([2, 20, 20, 512, 64, (8, 8), True],),  # Whisper-large (nh not multiple of 32; grid must give num_cores/b <= nkv)
)
def test_sdpa_decode_non_tile_aligned_heads(device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, cur_pos_tensor):
    """Regression test for models with num_heads not a multiple of 32 (e.g. Whisper-large with 20 heads).

    The output logical shape must preserve the unpadded head count so that downstream
    ops like nlp_concat_heads produce the correct hidden dimension.
    """
    if nkv > 1 and q_dtype != ttnn.bfloat16:
        pytest.skip("nkv > 1 requires q_dtype to be bfloat16")

    run_test_sdpa_decode_single_iter(
        device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, cur_pos_tensor, sharded_in=False, sharded_out=False
    )


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat16],
    ],
    ids=[
        "kv_bfp8",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size",
    ([1, 64, 8, 2048, 128, (8, 8)],),  # num q heads greater than 32
)
@pytest.mark.timeout(120)
def test_sdpa_decode_non_causal(device, b, nh, nkv, s, d, dtype, grid_size, q_dtype):
    if nkv > 1 and q_dtype != ttnn.bfloat16:
        pytest.skip("nkv > 1 requires q_dtype to be bfloat16")

    for _ in range(2):
        run_test_sdpa_decode_single_iter(
            device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, sharded_in=False, sharded_out=False, causal=False
        )
    assert device.cache_entries_counter.total == 1


@pytest.mark.parametrize("num_chunks", [1, 2, 3], ids=["inactive-core", "one-per-core", "multiple-per-core"])
def test_sdpa_decode_non_causal_chunk_distribution(device, num_chunks):
    """Exercise both sides of the single-local-chunk specialization with two cores per KV head."""
    torch.manual_seed(1234)
    heads, kv_heads, head_dim, chunk_size = 8, 2, 64, 32
    q = torch.randn(1, 1, heads, head_dim)
    k = torch.randn(1, kv_heads, num_chunks * chunk_size, head_dim)
    v = torch.randn_like(k)
    tq, tk, tv = (ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (q, k, v))
    out = ttnn.transformer.scaled_dot_product_attention_decode(
        tq,
        tk,
        tv,
        is_causal=False,
        program_config=ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(2, 2),
            q_chunk_size=32,
            k_chunk_size=chunk_size,
            max_cores_per_head_batch=2,
            exp_approx_mode=False,
        ),
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        ),
    )
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.permute(0, 2, 1, 3),
        k.repeat_interleave(heads // kv_heads, dim=1),
        v.repeat_interleave(heads // kv_heads, dim=1),
    )
    assert_with_pcc(ref.permute(0, 2, 1, 3), ttnn.to_torch(out), 0.999)


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat16, ttnn.bfloat16],
    ],
    ids=[
        "all_bfp16",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size, single_iter, cur_pos_tensor",
    ([32, 8, 1, 32768, 128, (8, 6), True, True],),  # Llama2-70B
)
def test_sdpa_decode_ignore_users(device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, single_iter, cur_pos_tensor):
    # Set odd users to -1 to test skipping users
    start_indices = [100 if bb % 2 == 0 else -1 for bb in range(b)]

    run_test_sdpa_decode_single_iter(
        device,
        b,
        nh,
        nkv,
        s,
        d,
        dtype,
        grid_size,
        q_dtype,
        cur_pos_tensor,
        sharded_in=False,
        sharded_out=False,
        start_indices=start_indices,
    )


@pytest.mark.parametrize(
    "kv_dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat16],
    ],
    ids=[
        "kv_bfp8_q_bf16",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size, cur_pos_tensor, sliding_window_size",
    ([8, 16, 4, 4096, 128, (8, 2), True, None],),  # llama 3.1 8b N300
    ids=["llama3.1-a"],
)
@pytest.mark.parametrize("block_size", (64,), ids=["paged_64"])
def test_sdpa_decode_paged_attention(
    device, b, nh, nkv, s, d, kv_dtype, grid_size, q_dtype, cur_pos_tensor, sliding_window_size, block_size, reset_seeds
):
    if s == 128 * 1024 and block_size != 64:
        # 128k sequence, block_size 64 tests the sizing of the page table CB
        pytest.skip("Skipping test for seq_len=128k with block_size!=64")
    run_test_sdpa_decode_paged_attention(
        device,
        b,
        nh,
        nkv,
        s,
        d,
        kv_dtype,
        grid_size,
        q_dtype,
        cur_pos_tensor,
        block_size=block_size,
        sharded_in=True,
        sharded_out=False,
        sliding_window_size=sliding_window_size,
    )

    assert device.num_program_cache_entries() == 4


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat16],
    ],
    ids=[
        "kv_bfp8",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size",
    [
        [32, 32, 8, 2048, 128, (10, 11)],
    ],
    ids=["blackhole_b32_nkv8"],
)
def test_sdpa_decode_kv_head_core_divisibility(device, b, nh, nkv, s, d, dtype, grid_size, q_dtype):
    """Regression test for github.com/tenstorrent/tt-metal/issues/40978.

    When floor(num_cores_available / B) yields a value that makes ceil(num_kv_heads / uncapped)
    a non-divisor of num_kv_heads, the old core allocation produced inconsistent counts causing
    a TT_FATAL crash at output core indexing.
    """
    run_test_sdpa_decode_single_iter(
        device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, cur_pos_tensor=True, sharded_in=False, sharded_out=False
    )


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat8_b],
    ],
    ids=[
        "all_bfp8",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size",
    ([1, 8, 1, 32768, 128, (8, 8)],),
)
def test_sdpa_decode_sharded(device, b, nh, nkv, s, d, dtype, grid_size, q_dtype):
    run_test_sdpa_decode_single_iter(
        device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, sharded_in=True, sharded_out=False
    )
    run_test_sdpa_decode_single_iter(
        device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, sharded_in=True, sharded_out=True
    )
    run_test_sdpa_decode_single_iter(
        device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, sharded_in=False, sharded_out=True
    )


@pytest.mark.parametrize("dtype, q_dtype", [[ttnn.bfloat8_b, ttnn.bfloat16]], ids=["kv_bfp8_q_bf16"])
@pytest.mark.parametrize("b, nh, nkv, s, d", ([32, 32, 8, 2048, 128], [8, 32, 8, 2048, 128]))
def test_sdpa_decode_sharded_q_block_wide_grid(device, b, nh, nkv, s, d, dtype, q_dtype):
    # The Q shard stays on the 8x4 block used by the model code while the op runs on the whole grid.
    grid = device.compute_with_storage_grid_size()
    if grid.x <= 8 or grid.y <= 4:
        pytest.skip(f"needs a grid wider than 8 and taller than 4, got {grid}")
    sub_core_grids = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3)),
            ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(grid.x - 1, 3)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 4), ttnn.CoreCoord(grid.x - 1, grid.y - 1)),
        ]
    )
    run_test_sdpa_decode_single_iter(
        device,
        b,
        nh,
        nkv,
        s,
        d,
        dtype,
        (grid.x, grid.y),
        q_dtype,
        sharded_in=True,
        sharded_out=False,
        sub_core_grids=sub_core_grids,
    )


@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat8_b],
    ids=["bfp8"],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d",
    ([16, 8, 1, 8192, 128],),  # Llama2-70B
)
def test_sdpa_decode_program_cache(device, b, nh, nkv, s, d, dtype, reset_seeds):
    dummy_tensors = []
    # One cur_pos vector for both outer passes: compute_program_hash includes cur_pos, so resampling
    # per iteration would compile extra programs for cur_pos_tensor=False paths (expected cache size 4).
    start_indices = np.random.randint(0, s - 1, b).tolist()
    start_indices[0] = s - 1
    for i in range(2):
        dummy_tensors.append(
            ttnn.as_tensor(
                torch.zeros(32, 32),
                device=device,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        dummy_tensors.append(
            ttnn.as_tensor(
                torch.zeros(1, 1, 32, 32 * 32),
                device=device,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(
                        ttnn.CoreRangeSet({num_to_corerange(32)}),
                        (32, 32),
                        ttnn.ShardOrientation.ROW_MAJOR,
                    ),
                ),
            )
        )
        run_test_sdpa_decode_single_iter(
            device,
            b,
            nh,
            nkv,
            s,
            d,
            dtype,
            (8, 6),
            dtype,
            sharded_in=False,
            sharded_out=False,
            start_indices=start_indices,
            cur_pos_tensor=True,
        )
        run_test_sdpa_decode_single_iter(
            device,
            b,
            nh,
            nkv,
            s,
            d,
            dtype,
            (8, 6),
            dtype,
            sharded_in=True,
            sharded_out=False,
            start_indices=start_indices,
            cur_pos_tensor=False,
        )
        run_test_sdpa_decode_single_iter(
            device,
            b,
            nh,
            nkv,
            s,
            d,
            dtype,
            (8, 6),
            dtype,
            sharded_in=True,
            sharded_out=True,
            start_indices=start_indices,
            cur_pos_tensor=False,
        )
        run_test_sdpa_decode_single_iter(
            device,
            b,
            nh,
            nkv,
            s,
            d,
            dtype,
            (8, 6),
            dtype,
            sharded_in=False,
            sharded_out=True,
            start_indices=start_indices,
            cur_pos_tensor=True,
        )

    assert device.num_program_cache_entries() == 4


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat16],
    ],
    ids=[
        "kv_bfp8_q_bf16",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size, sliding_window_size",
    [
        [4, 8, 1, 1024, 128, (8, 4), 128],  # Medium window
    ],
)
@pytest.mark.parametrize("cur_pos_tensor", [True], ids=["cur_pos_tensor"])
def test_sdpa_decode_sliding_window(
    device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, sliding_window_size, cur_pos_tensor
):
    """Test sliding window attention functionality."""

    if nkv > 1 and q_dtype != ttnn.bfloat16:
        pytest.skip("nkv > 1 requires q_dtype to be bfloat16")

    # Ensure sliding window is smaller than sequence length
    if sliding_window_size >= s:
        pytest.skip(f"Sliding window {sliding_window_size} must be smaller than sequence length {s}")

    # Test different window start positions to ensure all fill tile code paths are hit
    # when generating the sliding window
    k_values = [5, 10, 20, 30]

    test_positions = [
        *[
            (sliding_window_size + offset - 1) + 32 * k
            for k in k_values
            for offset in (15, 16, 17)
            # in first face, in second face (1st face completely filled), in second face (1st face completely filled + 2nd face partially filled)
        ],
        sliding_window_size * 2,
        sliding_window_size // 2,
        sliding_window_size - 1,
        s // 2,
        s - 10,
    ]
    for cur_pos in test_positions:
        if cur_pos >= s:
            continue

        # Test both cur_pos and cur_pos_tensor modes
        run_test_sdpa_decode_single_iter(
            device,
            b,
            nh,
            nkv,
            s,
            d,
            dtype,
            grid_size,
            q_dtype,
            cur_pos_tensor=cur_pos_tensor,
            sharded_in=False,
            sharded_out=False,
            start_indices=[cur_pos + i for i in range(b)],  # test a batch with different start positions
            sliding_window_size=sliding_window_size,
        )


@pytest.mark.parametrize("mask_dtype", [ttnn.bfloat16, ttnn.bfloat4_b])
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, dtype, grid_size",
    [
        (32, 8, 1, 2048, 128, ttnn.bfloat8_b, (8, 8)),
    ],
)
def test_sdpa_decode_broadcast_mask_batch(device, b, nh, nkv, s, d, dtype, grid_size, mask_dtype):
    run_test_sdpa_decode_broadcast_mask_batch(
        device,
        b=b,
        nh=nh,
        nkv=nkv,
        s=s,
        d=d,
        dtype=dtype,
        grid_size=grid_size,
        mask_dtype=mask_dtype,
    )


@pytest.mark.parametrize("d", [384], ids=["d384"])
def test_sdpa_decode_head_dim_not_divisible_by_dst_size(device, d, reset_seeds):
    # head_dim / 32 = 12 tiles is not a multiple of the 8-tile half-sync dest, exercising the output subblock split.
    run_test_sdpa_decode_single_iter(
        device,
        1,
        8,
        1,
        2048,
        d,
        ttnn.bfloat8_b,
        (8, 4),
        ttnn.bfloat16,
        cur_pos_tensor=False,
        sharded_in=False,
        sharded_out=False,
        override_k_chunk_size=128,
    )


def _decode_with_stale_rows(device, q, k, v, cur_pos, kv_dtype, block_size, k_chunk_size, mla_head_dim_v):
    """Runs decode on (k, v) as given and returns the output as float."""
    b, nkv, s, d = k.shape
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=32,
        k_chunk_size=k_chunk_size,
        max_cores_per_head_batch=4,
    )
    tt_q = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_pos = ttnn.from_torch(torch.tensor(cur_pos, dtype=torch.int32), device=device)
    page_table = None
    if block_size is not None:
        # Paged cache: blocks of every user, shuffled, with the page table mapping them back.
        blocks_per_user = s // block_size
        perm = torch.randperm(b * blocks_per_user, generator=torch.Generator().manual_seed(1))

        def to_paged(x):
            blocks = x.reshape(b, nkv, blocks_per_user, block_size, x.shape[-1]).permute(0, 2, 1, 3, 4)
            blocks = blocks.reshape(b * blocks_per_user, nkv, block_size, x.shape[-1])
            return blocks[perm.argsort()]

        k, v = to_paged(k), to_paged(v)
        page_table = ttnn.from_torch(perm.reshape(b, blocks_per_user).to(torch.int32), device=device)
    tt_k = ttnn.from_torch(k, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if mla_head_dim_v is not None:
        kwargs = dict(scale=d**-0.5, program_config=program_config)
        if page_table is None:
            out = ttnn.transformer.flash_multi_latent_attention_decode(
                tt_q, tt_k, head_dim_v=mla_head_dim_v, cur_pos_tensor=tt_pos, **kwargs
            )
        else:
            out = ttnn.transformer.paged_flash_multi_latent_attention_decode(
                tt_q, tt_k, head_dim_v=mla_head_dim_v, page_table_tensor=page_table, cur_pos_tensor=tt_pos, **kwargs
            )
    else:
        tt_v = ttnn.from_torch(v, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        kwargs = dict(cur_pos_tensor=tt_pos, scale=d**-0.5, program_config=program_config)
        if page_table is None:
            out = ttnn.transformer.scaled_dot_product_attention_decode(tt_q, tt_k, tt_v, **kwargs)
        else:
            out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                tt_q, tt_k, tt_v, page_table_tensor=page_table, **kwargs
            )
    return ttnn.to_torch(out).float()


@pytest.mark.parametrize("kv_dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bf16", "bfp8", "bfp4"])
@pytest.mark.parametrize(
    "block_size, k_chunk_size, mla_head_dim_v",
    [
        (None, 64, None),
        (None, 256, None),
        (32, 0, None),
        (64, 64, None),
        (None, 64, 32),
        (64, 0, 32),
    ],
    ids=["contiguous_chunk64", "contiguous_chunk256", "paged32_dynamic_chunk", "paged64_chunk64", "mla", "mla_paged64"],
)
def test_sdpa_decode_stale_kv_past_cur_pos(device, kv_dtype, block_size, k_chunk_size, mla_head_dim_v):
    """inf or NaN in the K and V rows past cur_pos (an uncleared or reused cache) must not change the output."""
    torch.manual_seed(0)
    b, nh, nkv, s, d = 4, 8, 1, 256, 64
    cur_pos = [0, 40, 116, 159]  # first row, top-half cut, bottom-half cut in a later chunk, last row of a tile
    q = torch.randn(1, b, nh, d)
    k = torch.randn(b, nkv, s, d)
    v = k[..., :mla_head_dim_v] if mla_head_dim_v is not None else torch.randn(b, nkv, s, d)
    past = torch.arange(s).view(1, 1, s, 1) > torch.tensor(cur_pos).view(b, 1, 1, 1)

    def run(stale):
        ks = k.masked_fill(past, stale)
        vs = ks[..., :mla_head_dim_v] if mla_head_dim_v is not None else v.masked_fill(past, stale)
        return _decode_with_stale_rows(device, q, ks, vs, cur_pos, kv_dtype, block_size, k_chunk_size, mla_head_dim_v)

    clean = run(0.0)
    scores = (q[0] @ k[:, 0].transpose(1, 2)) * d**-0.5
    att = torch.softmax(scores.masked_fill(past[:, :, :, 0], float("-inf")), -1)
    assert_with_pcc(att @ v[:, 0], clean[0, :, :nh], 0.99 if kv_dtype == ttnn.bfloat16 else 0.95)
    for stale in (float("inf"), float("nan")):
        out = run(stale)
        matches = torch.equal(out, clean)
        diff = (out - clean).abs()
        assert (
            matches
        ), f"rows past cur_pos = {stale}: max abs diff {diff.nan_to_num(0).max():.3g}, {diff.isnan().sum()} NaN"
