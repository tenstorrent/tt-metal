# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import numpy as np
import torch
import ttnn

from tests.ttnn.unit_tests.operations.sdpa.sdpa_test_utils import (
    run_test_sdpa_decode_multi_pos,
    run_test_sdpa_decode_single_iter,
    run_test_sdpa_decode_paged_attention,
    run_test_sdpa_decode_paged_attention_single_iter,
    run_test_sdpa_decode_ndpcc,
    run_test_sdpa_decode_broadcast_mask_batch,
    num_to_corerange,
    nearest_n,
    nearest_pow_2,
    get_chunk_size,
    comp_pcc,
    fa_rand,
)


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat8_b],
        [ttnn.bfloat16, ttnn.bfloat16],
        [ttnn.bfloat8_b, ttnn.bfloat16],
        [ttnn.bfloat4_b, ttnn.bfloat16],
    ],
    ids=[
        "all_bfp8",
        "all_bfp16",
        "kv_bfp8",
        "kv_bfp4",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size, single_iter, cur_pos_tensor",
    (
        # [32, 8, 1, 32768, 128, (8, 6), True, True],  # Llama2-70B
        # [16, 8, 1, 32768, 128, (8, 6), False, False],  # Llama2-70B
        [8, 8, 1, 32768, 128, (8, 6), True, False],  # Llama2-70B
        # [4, 8, 1, 32768, 128, (8, 6), True, False],  # Llama2-70B
        [32, 8, 1, 8192, 128, (8, 8), True, True],  # Mixtral8x7b
        # [32, 8, 1, 32768, 128, (8, 6), True, False],  # Llama2-70B
        # [4, 32, 8, 32768, 128, (8, 8), True, False],  # llama 3.1 8b
        [4, 32, 8, 8192, 128, (8, 8), True, True],  # llama 3.1 8b
        [32, 32, 8, 8192, 128, (8, 8), True, False],  # llama 3.1 8b
        # [4, 16, 4, 32768, 128, (8, 8), False, False],  # llama 3.1 8b
        # [1, 8, 1, 8192*16, 128, (1, 1), False, True],  # llama2-70B long seqlen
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
        # [ttnn.bfloat16, ttnn.bfloat16],
        [ttnn.bfloat8_b, ttnn.bfloat16],
    ],
    ids=[
        # "all_bfp16",
        "kv_bfp8",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size",
    (
        [32, 32, 8, 4224, 128, (8, 8)],  # llama3.2 vision encoder on n150
        [8, 16, 4, 4224, 128, (8, 8)],  # llama3.2 vision encoder on n300
        [32, 4, 1, 4224, 128, (8, 8)],  # llama3.2 vision encoder on n300
        [1, 64, 8, 2048, 128, (8, 8)],  # num q heads greater than 32
    ),
)
@pytest.mark.timeout(120)
def test_sdpa_decode_non_causal(device, b, nh, nkv, s, d, dtype, grid_size, q_dtype):
    if nkv > 1 and q_dtype != ttnn.bfloat16:
        pytest.skip("nkv > 1 requires q_dtype to be bfloat16")

    for _ in range(2):
        run_test_sdpa_decode_single_iter(
            device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, sharded_in=False, sharded_out=False, causal=False
        )
    assert device.num_program_cache_entries() == 1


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
        # [ttnn.bfloat8_b, ttnn.bfloat8_b],
        # [ttnn.bfloat16, ttnn.bfloat16],
        [ttnn.bfloat8_b, ttnn.bfloat16],
        # [ttnn.bfloat4_b, ttnn.bfloat16],
    ],
    ids=[
        # "all_bfp8",
        # "all_bfp16",
        "kv_bfp8_q_bf16",
        # "kv_bfp4",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size, cur_pos_tensor, sliding_window_size",
    (
        # [32, 8, 1, 32768, 128, (8, 6), True, None],  # Llama2-70B
        # [4, 32, 8, 4096, 128, (8, 8), True, None],  # llama 3.1 8b
        # [4, 16, 4, 32768, 128, (8, 8), True, None],
        # [32, 32, 8, 4096, 128, (8, 8), True, None],  # llama 3.1 8b
        [8, 16, 4, 4096, 128, (8, 2), True, None],  # llama 3.1 8b N300
        [1, 8, 1, 128 * 1024, 128, (8, 4), True, None],  # llama 3.1 8b N300
        [1, 32, 8, 32 * 1024, 128, (8, 1), True, None],  # llama3.1 8b (performance-batch-1 settings)
        [1, 4, 2, 1024 * 128, 128, (8, 8), True, 1024],  # gemma-3-27b on T3K
        [1, 8, 1, 1024 * 128, 64, (8, 8), True, 128],  # GPT-OSS
        # [32, 32, 8, 1024, 128, (8, 8), True, None],  # llama 3.1 8b (performance-batch-32 settings) -- Issue 21534: Breaking blackhole post commit tests
        # [1, 8, 1, 32768, 128, (8, 1), True, None],  # Llama2-70B
        # [16, 8, 1, 32768, 128, (8, 6), False, False, None],  # Llama2-70B
        # [8, 8, 1, 32768, 128, (8, 6), True, False, None],  # Llama2-70B
        # [4, 8, 1, 32768, 128, (8, 6), True, False, None],  # Llama2-70B
        # [32, 8, 1, 32768, 128, (8, 8), True, True, None],  # Mixtral8x7b
    ),
    ids=["llama3.1-a", "llama3.1-b", "llama3.1-c", "gemma-3-27b", "GPT-OSS"],
)
@pytest.mark.parametrize("block_size", (32, 64, 128), ids=["paged_32", "paged_64", "paged_128"])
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
    "kv_dtype, q_dtype",
    [
        [ttnn.bfloat16, ttnn.bfloat16],
    ],
    ids=[
        "all_bfp16",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size, cur_pos_tensor, sliding_window_size",
    (
        [1, 32, 8, 32 * 16, 128, (8, 1), True, None],  # Bug #37927: block_size=16 repro, s=512
        [1, 64, 8, 64 * 64, 64, (8, 1), True, None],  # Bug #37927: nh=64 d=64, q_chunk_size==head_size repro, s=4096
    ),
    ids=["paged-block16-regr", "paged-qchunk-eq-d-regr"],
)
@pytest.mark.parametrize("block_size", (16, 32, 64, 128), ids=["paged_16", "paged_32", "paged_64", "paged_128"])
def test_sdpa_decode_paged_attention_regressions(
    device, b, nh, nkv, s, d, kv_dtype, grid_size, q_dtype, cur_pos_tensor, sliding_window_size, block_size, reset_seeds
):
    """Regression tests for paged SDPA decode bug fixes (issue #37927).

    Bug 1: block_size=16 with multi-block sequences.
        b=1, nh=32, nkv=8, s=512, d=128, block_size=16 (bfloat16).
        With s=512 and block_size=16, this creates 32 blocks (512/16).
        The multi-block path had a bug that didn't manifest with larger
        block sizes (32, 64, 128) where fewer blocks are needed.

    Bug 2: q_chunk_size == head_size produces garbage output.
        b=1, nh=64, nkv=8, s=4096, d=64, block_size=64 (bfloat16).
        When d=64, the internal chunking logic had an edge case where
        q_chunk_size == head_size led to incorrect buffer handling.
    """
    TILE_HEIGHT = 32
    if block_size < TILE_HEIGHT:
        # Sub-tile block sizes only support causal path; test a single causal iteration
        padded_num_heads = nearest_pow_2(nearest_n(nh, n=32))
        cur_pos = s // 2
        k_chunk_size = get_chunk_size(cur_pos + 1, s)
        run_test_sdpa_decode_paged_attention_single_iter(
            device,
            b,
            nh,
            nkv,
            s,
            d,
            kv_dtype,
            grid_size,
            q_dtype,
            cur_pos=cur_pos,
            block_size=block_size,
            q_chunk_size=padded_num_heads,
            k_chunk_size=k_chunk_size,
            sharded_in=True,
            sharded_out=False,
        )
    else:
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


@pytest.mark.parametrize("block_size", (8, 16, 32), ids=["paged_8", "paged_16", "paged_32"])
@pytest.mark.parametrize(
    "sliding_window_size, cache_position_modulo, cur_pos",
    (
        [128, None, [40, 127, 300, 511]],
        [128, 256, [40, 200, 300, 1000]],
    ),
    ids=["sliding_window", "ring"],
)
@pytest.mark.parametrize("k_chunk_size", (32, 128))
def test_sdpa_decode_paged_sub_tile_block_window(
    device, block_size, sliding_window_size, cache_position_modulo, cur_pos, k_chunk_size, reset_seeds
):
    """Blocks smaller than a tile (#37927) with a sliding window, alone or over a ring cache (cache_position_modulo).

    The kernels move cur_pos into padded tile space, where each block takes a tile row of its own; the window start
    and the ring capacity have to move with it. block_size=32 is the control.
    """
    b, nh, nkv, d = len(cur_pos), 8, 2, 128
    grid_size = (8, 2)
    seq_len = 1024
    ring_len = cache_position_modulo or seq_len
    max_num_blocks_per_seq = ring_len // block_size
    max_num_blocks = b * max_num_blocks_per_seq

    torch.manual_seed(1234)
    K = fa_rand(b, nkv, seq_len, d)
    V = fa_rand(b, nkv, seq_len, d)
    Q = fa_rand(1, b, nh, d)

    def to_paged_cache(cache):
        if cache_position_modulo is not None:
            # A ring holds the last cache_position_modulo positions of each user, position p in slot p % modulo
            ring = torch.zeros(b, nkv, ring_len, d)
            for i, pos in enumerate(cur_pos):
                for p in range(max(0, pos + 1 - ring_len), pos + 1):
                    ring[i, :, p % ring_len] = cache[i, :, p]
            cache = ring
        return (
            cache[:, :, :ring_len]
            .reshape(b, nkv, max_num_blocks_per_seq, block_size, d)
            .transpose(1, 2)
            .reshape(max_num_blocks, nkv, block_size, d)
        )

    permutation = torch.randperm(max_num_blocks)
    page_table = torch.argsort(permutation).reshape(b, max_num_blocks_per_seq)

    dram_memcfg = ttnn.DRAM_MEMORY_CONFIG
    tt_K = ttnn.as_tensor(
        to_paged_cache(K)[permutation],
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=dram_memcfg,
    )
    tt_V = ttnn.as_tensor(
        to_paged_cache(V)[permutation],
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=dram_memcfg,
    )
    tt_Q = ttnn.as_tensor(Q, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram_memcfg)
    tt_page_table = ttnn.Tensor(page_table, ttnn.int32).to(device)
    cur_pos_tt = ttnn.Tensor(torch.tensor(cur_pos), ttnn.int32).to(device)

    scale = d**-0.5
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=grid_size,
        q_chunk_size=nearest_pow_2(nearest_n(nh, n=32)),
        k_chunk_size=k_chunk_size,
        exp_approx_mode=False,
    )
    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    modulo_kwargs = {} if cache_position_modulo is None else {"cache_position_modulo": cache_position_modulo}
    tt_out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
        tt_Q,
        tt_K,
        tt_V,
        tt_page_table,
        cur_pos_tensor=cur_pos_tt,
        scale=scale,
        sliding_window_size=sliding_window_size,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        memory_config=dram_memcfg,
        **modulo_kwargs,
    )
    tt_out = ttnn.to_torch(tt_out)[:, :, :nh, :]

    failing = []
    for i, pos in enumerate(cur_pos):
        start = max(0, pos + 1 - sliding_window_size)
        k = K[i, :, start : pos + 1].double().repeat_interleave(nh // nkv, dim=0)
        v = V[i, :, start : pos + 1].double().repeat_interleave(nh // nkv, dim=0)
        scores = torch.einsum("hd,hsd->hs", Q[0, i].double(), k) * scale
        expect = torch.einsum("hs,hsd->hd", torch.softmax(scores, dim=-1), v).float()
        passing, pcc = comp_pcc(expect, tt_out[0, i], 0.99)
        if not passing:
            failing.append(f"user {i} (cur_pos {pos}): {pcc}")
    assert not failing, "; ".join(failing)


def test_sdpa_decode_paged_sub_tile_block_ring_must_hold_whole_blocks(device, expect_error):
    """A ring of sub-tile blocks (cache_position_modulo) must wrap on a block boundary."""
    b, nh, nkv, d, block_size, modulo = 1, 8, 1, 64, 24, 64
    num_blocks = 4
    cache = torch.zeros(num_blocks, nkv, block_size, d)
    tt_K = ttnn.from_torch(cache, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_V = ttnn.from_torch(cache, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_Q = ttnn.from_torch(torch.zeros(1, b, nh, d), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_page_table = ttnn.Tensor(torch.arange(num_blocks, dtype=torch.int32).reshape(b, num_blocks), ttnn.int32).to(
        device
    )
    cur_pos_tt = ttnn.Tensor(torch.tensor([10], dtype=torch.int32), ttnn.int32).to(device)
    with expect_error(RuntimeError, "must be a multiple of the cache block size"):
        ttnn.transformer.paged_scaled_dot_product_attention_decode(
            tt_Q,
            tt_K,
            tt_V,
            tt_page_table,
            cur_pos_tensor=cur_pos_tt,
            sliding_window_size=modulo,
            cache_position_modulo=modulo,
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
    ([1, 8, 1, 1024, 512, (8, 8), True, None],),  # Gemma-style global attention; issue #44311
    ids=["paged-default-config-l1-regr"],
)
@pytest.mark.parametrize("block_size", (32,), ids=["paged_32"])
def test_sdpa_decode_paged_attention_default_config_regression(
    device, b, nh, nkv, s, d, kv_dtype, grid_size, q_dtype, cur_pos_tensor, sliding_window_size, block_size, reset_seeds
):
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
        use_program_config=False,
    )


def test_sdpa_decode_tree_reduction_power_of_2_regression(device):
    """Regression test for issue #38521: tree-reduction round count off-by-one for power-of-2 core counts.

    The formula `32 - __builtin_clz(num_cores_per_head)` computes floor(log2(n)) + 1,
    not ceil(log2(n)). For powers of 2 these differ by 1. With num_cores_per_head=64:
        32 - __builtin_clz(64) = 7, but ceil(log2(64)) = 6.
    This caused a TT_FATAL because 7 > MAX_TREE_REDUCTION_ROUNDS (6), even though
    64 cores genuinely fits in 6 binary-tree reduction rounds.

    By omitting program_config the op uses the full device grid with no
    max_cores_per_head_batch cap. With b=1 and nkv=1 this gives
    num_cores_per_head == total_device_cores. When that count is a power of 2
    (e.g. 64 on WH 8x8) the off-by-one fires.

    The fix: `(n <= 1) ? 0 : (32 - __builtin_clz(n - 1))`.
    """
    import torch

    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    if num_cores < 2 or (num_cores & (num_cores - 1)) != 0:
        pytest.skip(
            f"Device grid {grid.x}x{grid.y}={num_cores} cores is not a power of 2; "
            "bug only triggers on power-of-2 core counts"
        )

    b, nkv, nh, s, d = 1, 1, 8, 2048, 128

    torch.manual_seed(1234)
    Q = torch.randn(1, b, nh, d)
    K = torch.randn(b, nkv, s, d)
    V = torch.randn(b, nkv, s, d)

    dram = ttnn.DRAM_MEMORY_CONFIG
    tt_Q = ttnn.as_tensor(Q, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    tt_K = ttnn.as_tensor(K, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    tt_V = ttnn.as_tensor(V, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)

    start_indices_tt = ttnn.Tensor(torch.tensor([s // 2] * b, dtype=torch.int32), ttnn.int32).to(device)

    # Call without program_config so the op uses the full device grid.
    # With b=1, nkv=1: num_cores_per_head = total device cores (power of 2).
    # Before the fix, the tree-reduction round formula was off by one → TT_FATAL.
    tt_out = ttnn.transformer.scaled_dot_product_attention_decode(
        tt_Q,
        tt_K,
        tt_V,
        cur_pos_tensor=start_indices_tt,
        scale=d**-0.5,
        memory_config=dram,
    )
    assert tt_out is not None


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat8_b],
        [ttnn.bfloat16, ttnn.bfloat16],
    ],
    ids=[
        "all_bfp8",
        "all_bfp16",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size",
    (
        [1, 8, 1, 32768, 128, (8, 8)],
        [16, 8, 1, 32768, 128, (8, 8)],
    ),  # Llama2-70B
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


@pytest.mark.parametrize("device_params", [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}], indirect=True)
@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat8_b, ttnn.bfloat16],
    ],
    ids=[
        "bfp8_cache_bf16_act",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size",
    (
        [8, 8, 1, 2048, 128, (8, 4)],
        [8, 8, 1, 256, 128, (8, 4)],
    ),  # Llama2-70B
)
@pytest.mark.parametrize(
    "start_core, sub_core_grids",
    [
        (
            ttnn.CoreCoord(1, 0),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 9)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 9)),
                ]
            ),
        ),
    ],
)
def test_sdpa_decode_sharded_on_subcoregrids(
    device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, start_core, sub_core_grids
):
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
        sharded_in=True,
        sharded_out=True,
        start_core=start_core,
        sub_core_grids=sub_core_grids,
    )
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
        sharded_in=True,
        sharded_out=True,
        start_core=start_core,
        sub_core_grids=sub_core_grids,
    )
    assert device.num_program_cache_entries() == 1


@pytest.mark.skip("Skipping Perf Test in CI")
def test_sdpa_decode_perf(device):
    dtype = ttnn.bfloat8_b
    q_dtype = ttnn.bfloat16
    nh = 8
    nkv = 1
    d = 128
    grid_size = (8, 8)

    bs_combs = [
        (32, 2048),
        (16, 2048),
        (32, 8192),
        (16, 8192),
        (8, 8192),
        (16, 8192 * 2),
        (8, 8192 * 2),
        (16, 8192 * 4),
        (8, 8192 * 4),
        (4, 8192 * 4),
    ]

    for b, s in bs_combs:
        run_test_sdpa_decode_single_iter(  # different user pos
            device,
            b,
            nh,
            nkv,
            s,
            d,
            dtype,
            grid_size,
            q_dtype,
            sharded_in=True,
            sharded_out=True,
            start_indices=np.linspace(0, s - 1, b, dtype=np.int32).tolist(),
        )
        run_test_sdpa_decode_single_iter(  # all same user pos
            device,
            b,
            nh,
            nkv,
            s,
            d,
            dtype,
            grid_size,
            q_dtype,
            sharded_in=True,
            sharded_out=True,
            start_indices=[s - 1 for _ in range(b)],
        )


@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat8_b, ttnn.bfloat16],
    ids=["bfp8", "bf16"],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d",
    ([16, 8, 1, 8192, 128],),  # Llama2-70B
)
def test_sdpa_decode_program_cache(device, b, nh, nkv, s, d, dtype, reset_seeds):
    import torch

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


@pytest.mark.timeout(600)
@pytest.mark.skip("Skipping due to causing 45 minutes timeout on tt eager unit tests")
@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat16, ttnn.bfloat16],
        [ttnn.bfloat8_b, ttnn.bfloat8_b],
        [ttnn.bfloat4_b, ttnn.bfloat4_b],
    ],
    ids=[
        "bfp16_bfp16",
        "bfp8_bfp8",
        "bfp4_bfp4",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size",
    (
        # [16, 8, 1, 32768, 128, (8, 6)],  # Llama2-70B
        # [32, 8, 1, 32768, 128, (8, 8)],  # Llama2-70B
        [16, 8, 1, 32768, 128, (8, 6)],
    ),
)
def test_sdpa_decode_ndpcc(device, b, nh, nkv, s, d, dtype, grid_size, q_dtype):
    run_test_sdpa_decode_ndpcc(device, b, nh, nkv, s, d, dtype, grid_size, q_dtype)


@pytest.mark.parametrize(
    "dtype, q_dtype",
    [
        [ttnn.bfloat16, ttnn.bfloat16],
        [ttnn.bfloat8_b, ttnn.bfloat16],
    ],
    ids=[
        "all_bfp16",
        "kv_bfp8_q_bf16",
    ],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size, sliding_window_size",
    [
        # Test different sliding window sizes
        [1, 4, 2, 1024 * 16, 128, (8, 8), 1024],  # Gemma test
        [1, 8, 1, 1024 * 16, 128, (8, 8), 128],  # GPT-OSS test
        [4, 8, 1, 1024, 128, (8, 4), 64],  # Small window
        [4, 8, 1, 1024, 128, (8, 4), 128],  # Medium window
        [4, 8, 1, 1024, 128, (8, 4), 256],  # Large window
        [8, 16, 4, 2048, 128, (8, 8), 128],  # Multi-head with window
        [1, 8, 1, 4096, 128, (8, 4), 512],  # Long sequence with window
    ],
)
@pytest.mark.parametrize("cur_pos_tensor", [False, True])
def test_sdpa_decode_sliding_window(
    device, b, nh, nkv, s, d, dtype, grid_size, q_dtype, sliding_window_size, cur_pos_tensor
):
    """Test sliding window attention functionality."""
    from loguru import logger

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

        logger.info(f"Testing sliding window={sliding_window_size} at position {cur_pos}")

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


@pytest.mark.parametrize(
    "mask_dtype",
    [ttnn.bfloat4_b, ttnn.bfloat16],
    ids=["mask_bfp4", "mask_bf16"],
)
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, grid_size",
    [
        [32, 8, 1, 128, 128, (8, 4)],  # llama2-70B-style, batch=32 exposes OOB reads for batches 1-31
    ],
)
def test_sdpa_decode_broadcast_mask_batch(device, b, nh, nkv, s, d, grid_size, mask_dtype):
    """Regression test for issue #39910: mask batch-broadcast reads OOB DRAM."""
    run_test_sdpa_decode_broadcast_mask_batch(device, b, nh, nkv, s, d, ttnn.bfloat16, grid_size, mask_dtype)


@pytest.mark.timeout(120)
def test_sdpa_decode_row_major_q_interleaved_rejected(device, expect_error):
    """#58698: ROW_MAJOR Q in interleaved DRAM used to deadlock the kernels (reader fills the tiled Q CB,
    compute waits on the row-major Q CB) and hang the device. Validation must reject it instead.
    The identical Q in TILE layout is the control and must run."""
    torch.manual_seed(0)
    b, nh, s, d = 8, 8, 256, 128
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=32,
        k_chunk_size=128,
    )
    k = ttnn.from_torch(torch.randn(b, 1, s, d), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    v = ttnn.from_torch(torch.randn(b, 1, s, d), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    q_torch = torch.randn(1, b, nh, d)

    def run(q_layout):
        q = ttnn.from_torch(
            q_torch,
            dtype=ttnn.bfloat16,
            layout=q_layout,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return ttnn.transformer.scaled_dot_product_attention_decode(
            q, k, v, cur_pos=[100] * b, scale=d**-0.5, program_config=program_config
        )

    out = run(ttnn.TILE_LAYOUT)
    assert tuple(out.shape) == (1, b, nh, d)
    ttnn.deallocate(out)

    with expect_error(RuntimeError, "ROW_MAJOR Q is only supported when Q is HEIGHT_SHARDED"):
        run(ttnn.ROW_MAJOR_LAYOUT)
