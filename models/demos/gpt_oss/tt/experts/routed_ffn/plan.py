# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side sizing of the routed expert FFN program (op.py), table-addressed weights only.

A line-by-line port of UnifiedRoutedExpertFfnProgramFactory::create_descriptor (ttnn
experimental/deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_program_factory.cpp, ttnn main +
PR #67196) restricted to what gpt-oss reaches: weights_from_pages, ROW_MAJOR bf16 x read through x_row_index, fused
biases, ROW_MAJOR bf16 output, the default compute config. Every number here becomes a compile-time arg, a CB size, a
grid or a semaphore count of the program, so it must match the C++ bit for bit; the comments name the C++ variable
each value mirrors where the name differs.

Pure Python (no ttnn): plan() takes plain ints, so host tests can load this file directly.
"""

from types import SimpleNamespace

TILE = 32  # tt::constants::TILE_HEIGHT
# unified_routed_expert_ffn_types.hpp
CORE_GRID_X = 11  # kCoreGridX
CORE_GRID_Y = 8  # kCoreGridY
GROUP_TALL_FROM_M_TILES = 128  # kGroupTallFromMTiles
MAX_GLOBAL_EXPERTS = 1024  # MAX_GLOBAL_EXPERTS (TILE_HW)
MAX_LOCAL_EXPERTS = 256  # MAX_LOCAL_EXPERTS
UINT32_MAX = (1 << 32) - 1

# CB indices (program factory's anonymous namespace)
CB_IN0_X = 0
CB_IN1_GATE = 1
CB_IN1_UP = 2
CB_IN1_DOWN = 3
CB_GATE_INT = 4
CB_UP_INT = 5
CB_ACTIVATED = 6
CB_PARTIALS_GU = 7
CB_PARTIALS_D = 8
CB_OUT = 9
CB_COUNTS_SCRATCH = 10
CB_IDX_SCRATCH = 11
CB_IN0_DOWN_FULL = 12
CB_PARTIALS_UP = 13
CB_START_SCRATCH_READER = 15
CB_X_RM = 16
CB_GATE_BIAS = 17
CB_UP_BIAS = 18
CB_DOWN_BIAS = 19
CB_X_TILIZED = 20
CB_X_ROW_IDX = 21
CB_ZERO_ROW = 22
CB_PAGES_READER = 23
CB_PAGES_WRITER = 24

# tt::tile_size of the data formats this op uses (32x32 tiles)
TILE_BYTES_BF16 = 2048  # Float16_b
TILE_BYTES_BF8 = 1088  # Bfp8_b
TILE_BYTES_BF4 = 576  # Bfp4_b
BF16_DATUM_BYTES = 2  # tt::datum_size(Float16_b)

FP32_DEST_ACC_EN = False  # kFp32DestAccEn
DST_CAPACITY = 4 if FP32_DEST_ACC_EN else 8
CB_OUT_STAGE_COUNT = 2  # cb_out_stage_count
L1_SCRATCH_MARGIN = 48 * 1024
WIDEN_M_MIN_TILES_PER_BLOCK = 4096  # kWidenMMinTilesPerBlock
MIN_CHUNK_M_TILES = 16  # kMinChunkMTiles


def _ceil_div(a, b):
    return (a + b - 1) // b


def _largest_divisor_up_to(n, cap):
    """The largest c in [1, cap] dividing n (the C++ subblock-width loops: cand = cap down to 1)."""
    for cand in range(cap, 0, -1):
        if n % cand == 0:
            return cand
    return 1


def plan(
    *,
    grid_x,
    grid_y,
    m_tiles,
    experts_per_chip,
    k_gate_tiles,
    n_gate_tiles,
    k_down_tiles,
    n_down_tiles,
    weight_tile_bytes,
    bias_tile_bytes,
    pages_page_bytes,
    has_zero_row,
    l1_size_per_core,
    l1_reserved,
    l1_end,
    dram_align,
):
    """All host-computed numbers of one program. Arguments (the C++ source of each):
    grid_x, grid_y        compute_with_storage_grid_size()
    m_tiles               op.m_tiles = ceil(max_dispatched_tokens_per_expert / 32)
    experts_per_chip      weight_pages volume / row words
    k_gate_tiles          x padded width / 32 (K_gate_tiles)
    n_gate_tiles          op.weights_n_gate_up (N_gate_tiles_full)
    k_down_tiles          op.weights_k_down (K_down_tiles)
    n_down_tiles          op.weights_n_down (N_down_tiles_full)
    weight_tile_bytes     tt::tile_size(op.weights_dtype) (gate = up = down)
    bias_tile_bytes       tt::tile_size(gate_biases[0].dtype()) (bias_ts)
    pages_page_bytes      weight_pages aligned page size (pages_scratch_bytes)
    has_zero_row          zero_output_row != UINT32_MAX (output_row_major is always on here)
    l1_size_per_core      device->l1_size_per_core()
    l1_reserved           allocator base address of L1
    l1_end                op.l1_end (0: the whole L1)
    dram_align            DRAM alignment (ROW_MAJOR output segment check)
    """
    M_tiles_full = m_tiles
    K_gate_tiles = k_gate_tiles
    N_gate_tiles_full = n_gate_tiles
    K_down_tiles = k_down_tiles
    N_down_tiles_full = n_down_tiles

    GRID_X = CORE_GRID_X
    GRID_Y = CORE_GRID_Y
    # Expert groups (from_pages is always true here)
    tall = M_tiles_full >= GROUP_TALL_FROM_M_TILES
    splits_evenly = N_gate_tiles_full % grid_x == 0
    NGX = 2 if grid_x >= 12 and (tall or not splits_evenly) else 1
    GRID_Y = max(2, grid_y // 2) if tall else 2
    NGY = max(1, min(grid_y // GRID_Y, experts_per_chip))
    NG = NGX * NGY
    kMaxChunkMTiles = 4 * GRID_Y
    chunk_M_tiles = kMaxChunkMTiles
    in0_block_w_gu = 16
    assert grid_x >= CORE_GRID_X and grid_y >= GRID_Y * NGY, (
        f"unified_routed_expert_ffn: expected at least {CORE_GRID_X}x{CORE_GRID_Y} compute grid, got "
        f"{grid_x}x{grid_y}"
    )
    if NGX > 1:
        GRID_X = grid_x // NGX
    else:
        best_pad = _ceil_div(N_gate_tiles_full, GRID_X) * GRID_X
        for x in range(CORE_GRID_X + 1, grid_x + 1):
            pad = _ceil_div(N_gate_tiles_full, x) * x
            if pad < best_pad:
                best_pad = pad
                GRID_X = x
    assert GRID_X <= grid_x, f"GRID_X ({GRID_X}) exceeds the compute grid width ({grid_x})"
    per_core_M_max = chunk_M_tiles // GRID_Y
    assert (
        per_core_M_max * GRID_Y == chunk_M_tiles and per_core_M_max >= 1
    ), f"chunk_M_tiles ({chunk_M_tiles}) must be a positive multiple of GRID_Y ({GRID_Y})"
    per_core_M = per_core_M_max

    bias_slots = 2  # from_pages
    bias_ts = bias_tile_bytes  # fuse_bias is always on here
    pages_scratch_bytes = pages_page_bytes

    while in0_block_w_gu > 1 and K_gate_tiles % in0_block_w_gu != 0:
        in0_block_w_gu -= 1

    per_core_N_gu = _ceil_div(N_gate_tiles_full, GRID_X)
    per_core_N_d = _ceil_div(N_down_tiles_full, GRID_X)
    N_gate_tiles_padded = per_core_N_gu * GRID_X
    K_down_tiles_padded = N_gate_tiles_padded
    # Table-addressed weights: no ND-sharded weight tensors (gate / up / down shard widths are 0).
    gu_shard_w = 0
    d_shard_w = 0

    in0_block_w_d = per_core_N_gu
    assert (
        K_down_tiles_padded % in0_block_w_d == 0
    ), f"K_down_tiles_padded ({K_down_tiles_padded}) must be divisible by in0_block_w_d ({in0_block_w_d})"

    gu_out_subblock_h = 1
    gu_out_subblock_w = _largest_divisor_up_to(per_core_N_gu, DST_CAPACITY)
    assert gu_out_subblock_h * gu_out_subblock_w <= DST_CAPACITY
    d_out_subblock_h = 1
    d_sub_w = _largest_divisor_up_to(per_core_N_d, DST_CAPACITY)
    if d_sub_w < 3:
        d_sub_w = min(DST_CAPACITY, per_core_N_d)
    d_out_subblock_w = d_sub_w
    d_in1_num_subblocks = _ceil_div(per_core_N_d, d_out_subblock_w)
    d_out_subblock_w_tail = per_core_N_d - (d_in1_num_subblocks - 1) * d_out_subblock_w
    d_subblocks_exact = d_out_subblock_w_tail == d_out_subblock_w

    # output_row_major is always on here
    assert d_subblocks_exact, (
        f"unified_routed_expert_ffn: a ROW_MAJOR output needs per_core_N_d ({per_core_N_d}) to be a multiple of the "
        f"down subblock width ({d_out_subblock_w})"
    )
    cb_out_tiles = per_core_N_d * CB_OUT_STAGE_COUNT
    rm_out_row_bytes = N_down_tiles_full * TILE * 2
    assert (per_core_N_d * TILE * 2) % dram_align == 0 and rm_out_row_bytes % dram_align == 0, (
        f"unified_routed_expert_ffn: ROW_MAJOR output row segments ({per_core_N_d * TILE * 2} B) must be "
        f"{dram_align}-B aligned"
    )

    # Data formats: x is row-major (tilized to bf8_b), intermediates bf8_b, partials bf16, output bf16 (ROW_MAJOR).
    in0_x_tile_size = TILE_BYTES_BF8
    gate_tile_size = up_tile_size = down_tile_size = weight_tile_bytes
    out_tile_size = TILE_BYTES_BF16
    intermed_tile_size = TILE_BYTES_BF8
    partials_gu_tile_size = TILE_BYTES_BF16
    partials_d_tile_size = TILE_BYTES_BF16

    def cb_footprint_bytes(M, w_gu):
        total = M * w_gu * 2 * in0_x_tile_size  # cb_in0_x
        total += M * w_gu * partials_gu_tile_size  # cb_x_rm (x_is_row_major)
        total += M * w_gu * in0_x_tile_size  # cb_x_tilized
        total += w_gu * per_core_N_gu * 2 * gate_tile_size
        total += w_gu * per_core_N_gu * 2 * up_tile_size
        total += in0_block_w_d * per_core_N_d * 2 * down_tile_size
        total += M * per_core_N_gu * intermed_tile_size  # cb_gate_intermed
        total += M * per_core_N_gu * intermed_tile_size  # cb_activated
        total += M * per_core_N_gu * partials_gu_tile_size  # cb_mm_partials_gu
        total += M * per_core_N_gu * partials_gu_tile_size  # cb_mm_partials_up
        total += M * per_core_N_d * partials_d_tile_size  # cb_mm_partials_d
        total += cb_out_tiles * out_tile_size
        total += M * in0_block_w_d * 2 * intermed_tile_size  # cb_in0_down_full
        total += bias_slots * (2 * per_core_N_gu + per_core_N_d) * bias_ts
        total += 3 * pages_scratch_bytes
        if has_zero_row:
            total += rm_out_row_bytes
        total += M * TILE * 4  # cb_x_row_idx (x_indexed is always on here)
        return total

    assert l1_size_per_core > l1_reserved + L1_SCRATCH_MARGIN, (
        f"unexpected L1 geometry: l1_size_per_core ({l1_size_per_core}) <= reserved base ({l1_reserved}) + margin "
        f"({L1_SCRATCH_MARGIN})"
    )
    l1_end_eff = min(l1_end, l1_size_per_core) if l1_end != 0 else l1_size_per_core
    assert l1_end_eff > l1_reserved + L1_SCRATCH_MARGIN, (
        f"unified_routed_expert_ffn: l1_end ({l1_end_eff}) leaves no L1 above the reserved base ({l1_reserved}) + "
        f"margin ({L1_SCRATCH_MARGIN})"
    )
    l1_budget = l1_end_eff - l1_reserved - L1_SCRATCH_MARGIN

    def fit_config(requested_M):
        for M in range(requested_M, 0, -1):
            if requested_M % M != 0:
                continue
            for w in range(min(in0_block_w_gu, K_gate_tiles), 0, -1):
                if K_gate_tiles % w == 0 and cb_footprint_bytes(M, w) <= l1_budget:
                    return M, w
        return 0, 0

    fit_M, fit_w = fit_config(per_core_M)
    assert fit_M != 0, (
        "unified_routed_expert_ffn: per-core CBs do not fit in L1 even at the smallest config (per_core_M=1, "
        f"in0_block_w_gu=1): need {cb_footprint_bytes(1, 1)} B but only {l1_budget} B available "
        f"(emb={N_down_tiles_full * TILE}, hidden={N_gate_tiles_full * TILE}, grid {GRID_X}x{GRID_Y})"
    )
    wide_M, wide_w = fit_config(per_core_M * 2)
    if wide_M == per_core_M * 2 and wide_w < fit_w:
        extra_blocks = K_gate_tiles // wide_w - K_gate_tiles // fit_w
        weight_tiles = 2 * K_gate_tiles * N_gate_tiles_full + K_down_tiles * N_down_tiles_full
        if extra_blocks > 0 and weight_tiles // extra_blocks >= WIDEN_M_MIN_TILES_PER_BLOCK:
            fit_M, fit_w = wide_M, wide_w
    elif wide_M == per_core_M * 2 and wide_w == fit_w:  # (from_pages)
        fit_M = wide_M

    per_core_M = fit_M
    in0_block_w_gu = fit_w
    chunk_M_tiles = per_core_M * GRID_Y
    assert (
        K_gate_tiles % in0_block_w_gu == 0
    ), f"K_gate_tiles ({K_gate_tiles}) must be divisible by in0_block_w_gu ({in0_block_w_gu})"

    min_chunk = chunk_M_tiles if chunk_M_tiles < MIN_CHUNK_M_TILES else MIN_CHUNK_M_TILES
    num_chunks = _ceil_div(M_tiles_full, min_chunk)

    gu_in0_num_subblocks = per_core_M // gu_out_subblock_h
    gu_in1_num_subblocks = per_core_N_gu // gu_out_subblock_w
    gu_in0_block_num_tiles = per_core_M * in0_block_w_gu
    gu_in0_subblock_num_tiles = gu_out_subblock_h * in0_block_w_gu
    gu_in1_block_num_tiles = in0_block_w_gu * per_core_N_gu
    gu_in1_block_w = per_core_N_gu
    gu_num_blocks = K_gate_tiles // in0_block_w_gu
    gu_out_block_num_tiles = per_core_M * per_core_N_gu

    d_in0_num_subblocks = per_core_M // d_out_subblock_h
    d_in0_block_num_tiles = per_core_M * in0_block_w_d
    d_in0_subblock_num_tiles = d_out_subblock_h * in0_block_w_d
    d_in1_block_num_tiles = in0_block_w_d * per_core_N_d
    d_in1_block_w = per_core_N_d
    d_num_blocks = K_down_tiles_padded // in0_block_w_d
    d_out_block_num_tiles = per_core_M * per_core_N_d

    # Ring checks (check_ring): a CB ring must be a whole number of the finest push its kernels issue.
    def check_ring(name, ring, granule):
        assert granule > 0 and ring % granule == 0, (
            f"unified_routed_expert_ffn: {name} ring ({ring} tiles) is not a whole number of the {granule}-tile "
            "granule its kernels push; the FIFO pointer would never land on fifo_limit"
        )

    check_ring("cb_in0_x", gu_in0_block_num_tiles * 2, in0_block_w_gu)
    check_ring("cb_x_rm", gu_in0_block_num_tiles, in0_block_w_gu)
    check_ring("cb_x_tilized", gu_in0_block_num_tiles, in0_block_w_gu)
    check_ring("cb_gate_intermed", gu_out_block_num_tiles, gu_out_subblock_h * gu_out_subblock_w)
    check_ring("cb_partials_gu", gu_out_block_num_tiles, gu_out_subblock_h * gu_out_subblock_w)
    check_ring("cb_partials_up", gu_out_block_num_tiles, gu_out_subblock_h * gu_out_subblock_w)
    check_ring("cb_activated", gu_out_block_num_tiles, per_core_M * in0_block_w_d)
    d_row_granule = d_out_subblock_h * (d_out_subblock_w if d_subblocks_exact else per_core_N_d)
    check_ring("cb_mm_partials_d", d_out_block_num_tiles, d_row_granule)
    check_ring("cb_out", cb_out_tiles, d_row_granule)
    check_ring("cb_in0_down_full", d_in0_block_num_tiles * 2, d_in0_block_num_tiles)
    check_ring("cb_in1_gate", gu_in1_block_num_tiles * 2, gu_in1_block_num_tiles)
    check_ring("cb_in1_up", gu_in1_block_num_tiles * 2, gu_in1_block_num_tiles)
    check_ring("cb_in1_down", d_in1_block_num_tiles * 2, d_in1_block_num_tiles)

    # Two-RISC weight reads: UP_SPLIT always (kEnableSplitUp), DOWN_SPLIT when a down block has >= 2 K-rows.
    up_mode = 2
    split_down = in0_block_w_d >= 2  # kEnableSplitDown
    down_split_k = in0_block_w_d // 2 if split_down else in0_block_w_d

    return SimpleNamespace(
        # grid / expert groups
        GRID_X=GRID_X,
        GRID_Y=GRID_Y,
        NGX=NGX,
        NGY=NGY,
        NG=NG,
        # dims (tiles)
        M_tiles_full=M_tiles_full,
        K_gate_tiles=K_gate_tiles,
        N_gate_tiles_full=N_gate_tiles_full,
        K_down_tiles=K_down_tiles,
        K_down_tiles_padded=K_down_tiles_padded,
        N_down_tiles_full=N_down_tiles_full,
        per_core_M=per_core_M,
        per_core_N_gu=per_core_N_gu,
        per_core_N_d=per_core_N_d,
        in0_block_w_gu=in0_block_w_gu,
        in0_block_w_d=in0_block_w_d,
        chunk_M_tiles=chunk_M_tiles,
        num_chunks=num_chunks,
        gu_shard_w=gu_shard_w,
        d_shard_w=d_shard_w,
        # subblocks / phase numbers
        gu_out_subblock_h=gu_out_subblock_h,
        gu_out_subblock_w=gu_out_subblock_w,
        d_out_subblock_h=d_out_subblock_h,
        d_out_subblock_w=d_out_subblock_w,
        d_out_subblock_w_tail=d_out_subblock_w_tail,
        gu_in0_num_subblocks=gu_in0_num_subblocks,
        gu_in1_num_subblocks=gu_in1_num_subblocks,
        gu_in0_block_num_tiles=gu_in0_block_num_tiles,
        gu_in0_subblock_num_tiles=gu_in0_subblock_num_tiles,
        gu_in1_block_num_tiles=gu_in1_block_num_tiles,
        gu_in1_block_w=gu_in1_block_w,
        gu_num_blocks=gu_num_blocks,
        gu_out_block_num_tiles=gu_out_block_num_tiles,
        d_in0_num_subblocks=d_in0_num_subblocks,
        d_in1_num_subblocks=d_in1_num_subblocks,
        d_in0_block_num_tiles=d_in0_block_num_tiles,
        d_in0_subblock_num_tiles=d_in0_subblock_num_tiles,
        d_in1_block_num_tiles=d_in1_block_num_tiles,
        d_in1_block_w=d_in1_block_w,
        d_num_blocks=d_num_blocks,
        d_out_block_num_tiles=d_out_block_num_tiles,
        # CB sizing
        cb_out_tiles=cb_out_tiles,
        rm_out_row_bytes=rm_out_row_bytes,
        bias_slots=bias_slots,
        pages_scratch_bytes=pages_scratch_bytes,
        in0_x_tile_size=in0_x_tile_size,
        weight_tile_size=gate_tile_size,
        out_tile_size=out_tile_size,
        intermed_tile_size=intermed_tile_size,
        partials_gu_tile_size=partials_gu_tile_size,
        partials_d_tile_size=partials_d_tile_size,
        l1_budget=l1_budget,
        cb_footprint=cb_footprint_bytes(per_core_M, in0_block_w_gu),
        # two-RISC weight reads
        up_mode=up_mode,
        reader_reads_up=up_mode == 0,
        reader_mcasts_up=up_mode in (0, 2),
        split_down=split_down,
        down_split_k=down_split_k,
    )
