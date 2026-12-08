// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute kernel for streaming Blackhole FP32 Ozaki matrix multiplication:
//   O = activation(op(A) * B + bias) + residual
//
// Unlike the L1-resident kernel (which pins all of B in L1), this kernel streams
// arbitrarily large M, K, N and batched/broadcast tensors one output block
// `(batch, m_block, n_block)` of size up to `(m_block_max_tiles x n_block_max_tiles)`
// at a time. CB waits/reserves/pops always use fixed max-block slot sizes so reader,
// writer, and compute stay lockstep-synchronized on fixed CB strides.
//
// Compile-time modes (set by OzakiMatmulStreamingProgramFactory):
//   TRANSPOSE_A == 1   - Fuses exact-FP32 in-DEST transpose (`transpose_tile`) on slice 0 of A.
//   SPLIT_K == 1       - `k_splits` cores split K for each output block; workers (`split_idx > 0`)
//                        compute their partial sum in `cb_k_accum_dst` and skip epilogue; leader
//                        (`split_idx == 0`) reduces peer partials from `cb_splitk_recv` via
//                        hardware FP32 L1-acc before running the optional epilogue.
//   NEED_ACC == 1      - K is split into multiple `k_block_max_tiles` chunks (or SPLIT_K == 1).
//                        Accumulates into a single-slot FP32 L1 buffer using `pack_reconfig_l1_acc(1)`:
//                          * DIRECT_L1_ACC == 1 (!HAS_EPILOGUE): accumulates directly into `cb_output`.
//                          * DIRECT_L1_ACC == 0 (HAS_EPILOGUE): accumulates into `cb_accum`,
//                            then runs a 4-column-chunked epilogue pass into `cb_output`.
//   NEED_ACC == 0      - Entire K fits in one K-block: computes matmul + inline epilogue
//                        directly in DEST and packs straight to `cb_output`.
//   HAS_BIAS / BIAS_IS_1ROW / HAS_GELU / HAS_RESID - Optional fused epilogue stages.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#if TRANSPOSE_A || (INLINE_SLICE_B && TRANSPOSE_B)
#include "api/compute/transpose.h"
#endif
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "../ozaki_sfpu_helpers.hpp"

namespace {

constexpr uint32_t kDestHalfTiles = 4u;  // Half of the 8 FP32 DEST registers (DEST[0..3] vs DEST[4..7])
constexpr int kDestHalfStride = 4;       // Tile stride passed to OZ_BINOP_D between the two DEST halves
constexpr uint32_t kSfpConfigResetReg = 0xFu;

static inline uint32_t min_u32(uint32_t lhs, uint32_t rhs) {
    return (lhs < rhs) ? lhs : rhs;
}

// Balanced 1D partition of `total` items into `parts` contiguous chunks (first `total % parts` chunks get +1).
static inline void split_range(uint32_t total, uint32_t parts, uint32_t idx, uint32_t& start, uint32_t& len) {
    const uint32_t base = total / parts;
    const uint32_t extra = total % parts;
    if (idx < extra) {
        len = base + 1u;
        start = idx * base + idx;
    } else {
        len = base;
        start = idx * base + extra;
    }
}

// Slices one FP32 row-segment of A (`k_tiles_in_block` tiles in `cb_input_a`) into `NUM_SLICES_A`
// `bfp8_b` slices inside `cb_a_slices`. Ping-pongs across the two 4-tile DEST halves
// (Half 0: DEST[0..1] resid + DEST[2..3] prev; Half 1: DEST[4..5] resid + DEST[6..7] prev) using
// `semaphore::MATH_DONE` (max = 2) so TRISC_PACK overlaps 100% with TRISC_UNPACK + TRISC_MATH.
template <uint32_t NUM_SLICES_A>
static inline void slice_input_row_to_bfp8(
    uint32_t cb_input_a,
    uint32_t cb_a_slices,
    uint32_t cb_quantized_slice_tmp,
    uint32_t k_tiles_in_block) {
    constexpr uint32_t a_slice_pipe_sem = semaphore::UNPACK_MATH_DONE;
    constexpr uint32_t a_slice_unpack_sem = semaphore::PACK_DONE;
    pack_reconfig_data_format(cb_a_slices);

    uint32_t k_group_start = 0;
    if (k_tiles_in_block >= 3u) {
        tile_regs_acquire();
        for (; k_group_start + 2u < k_tiles_in_block; k_group_start += kDestHalfTiles) {
            const uint32_t n0 = 2u;
            const uint32_t n1 = min_u32(k_tiles_in_block - k_group_start - 2u, 2u);

            for (uint32_t slice_idx = 0; slice_idx < NUM_SLICES_A; ++slice_idx) {
                if (slice_idx == 0) {
                    if (k_group_start > 0) {
                        MATH((TTI_STALLWAIT(p_stall::STALL_MATH | p_stall::STALL_CFG, p_stall::WAIT_SFPU)));
                    }
                    reconfig_data_format_srca(cb_input_a);
#if TRANSPOSE_A
                    transpose_init(cb_input_a);
#else
                    copy_init(cb_input_a);
#endif
                } else if (slice_idx == 1) {
                    reconfig_data_format_srca(cb_a_slices);
                    copy_init(cb_a_slices);
                }

                for (uint32_t half = 0; half < 2u; ++half) {
                    const uint32_t cnt = (half == 0) ? n0 : n1;
                    const uint32_t dest_base = half * 4u;
                    const uint32_t tile_base = k_group_start + half * 2u;

                    if (slice_idx == 0) {
                        MATH((TTI_SEMWAIT(
                            p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                            semaphore::t6_sem(a_slice_pipe_sem),
                            p_stall::STALL_ON_MAX)));
#if TRANSPOSE_A
                        for (uint32_t t = 0; t < cnt; ++t) {
                            transpose_tile(cb_input_a, tile_base + t, dest_base + t);
                        }
#else
                        for (uint32_t t = 0; t < cnt; ++t) {
                            copy_tile(cb_input_a, tile_base + t, dest_base + t);
                        }
#endif
                        MATH((t6_semaphore_post<p_stall::MATH>(a_slice_pipe_sem)));
                    } else {
                        UNPACK((TTI_SEMWAIT(
                            p_stall::STALL_UNPACK | p_stall::STALL_SYNC,
                            semaphore::t6_sem(a_slice_unpack_sem),
                            p_stall::STALL_ON_ZERO)));
                        UNPACK((t6_semaphore_get<p_stall::NONE>(a_slice_unpack_sem)));
                        MATH((TTI_SEMWAIT(
                            p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                            semaphore::t6_sem(a_slice_pipe_sem),
                            p_stall::STALL_ON_MAX)));
                        const uint32_t prev_base = (slice_idx - 1u) * k_tiles_in_block + tile_base;
                        for (uint32_t t = 0; t < cnt; ++t) {
                            copy_tile(cb_a_slices, prev_base + t, dest_base + 2u + t);
                        }
                        if (k_group_start == 0 && slice_idx == 1 && half == 0) {
                            OZ_CFG_SUB();
                            OZ_LOAD_BINOP_REPLAY(2, false);
                        }
                        for (uint32_t t = 0; t < cnt; ++t) {
                            // DEST[dest_base + t] -= DEST[dest_base + 2 + t]
                            OZ_BINOP_D_FAST(dest_base + t);
                        }
                        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                        MATH((t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(a_slice_pipe_sem)));
                    }

                    PACK((TTI_SEMWAIT(
                        p_stall::STALL_TDMA | p_stall::STALL_THCON | p_stall::STALL_SYNC,
                        semaphore::t6_sem(a_slice_pipe_sem),
                        p_stall::STALL_ON_ZERO)));
                    const uint32_t cur_base = slice_idx * k_tiles_in_block + tile_base;
                    for (uint32_t t = 0; t < cnt; ++t) {
                        pack_tile<true>(dest_base + t, cb_a_slices, cur_base + t);
                    }
                    if (slice_idx + 1 < NUM_SLICES_A) {
                        PACK((t6_semaphore_post<p_stall::PACK>(a_slice_unpack_sem)));
                    }
                    PACK((t6_semaphore_get<p_stall::PACK>(a_slice_pipe_sem)));
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }

    if (k_group_start < k_tiles_in_block) {
        // Tail of 1 or 2 tiles: single-half SyncFull fallback.
        const uint32_t group_size = k_tiles_in_block - k_group_start;
        for (uint32_t slice_idx = 0; slice_idx < NUM_SLICES_A; ++slice_idx) {
            if (slice_idx > 0) {
                cb_wait_front(cb_quantized_slice_tmp, 1);
            }
            tile_regs_acquire();
            if (slice_idx == 0) {
                reconfig_data_format_srca(cb_input_a);
#if TRANSPOSE_A
                transpose_init(cb_input_a);
                for (uint32_t t = 0; t < group_size; ++t) {
                    transpose_tile(cb_input_a, k_group_start + t, t);
                }
#else
                copy_init(cb_input_a);
                for (uint32_t t = 0; t < group_size; ++t) {
                    copy_tile(cb_input_a, k_group_start + t, t);
                }
#endif
            } else {
                if (slice_idx == 1) {
                    reconfig_data_format_srca(cb_a_slices);
                    copy_init(cb_a_slices);
                    OZ_CFG_SUB();
                    OZ_LOAD_BINOP_REPLAY(2, false);
                }
                const uint32_t prev_base = (slice_idx - 1u) * k_tiles_in_block + k_group_start;
                for (uint32_t t = 0; t < group_size; ++t) {
                    copy_tile(cb_a_slices, prev_base + t, 2u + t);
                }
                for (uint32_t t = 0; t < group_size; ++t) {
                    OZ_BINOP_D_FAST(t);
                }
            }
            tile_regs_commit();
            if (slice_idx > 0) {
                cb_pop_front(cb_quantized_slice_tmp, 1);
            }
            if (slice_idx + 1 < NUM_SLICES_A) {
                cb_reserve_back(cb_quantized_slice_tmp, 1);
            }
            tile_regs_wait();
            const uint32_t cur_base = slice_idx * k_tiles_in_block + k_group_start;
            for (uint32_t t = 0; t < group_size; ++t) {
                pack_tile<true>(t, cb_a_slices, cur_base + t);
            }
            if (slice_idx + 1 < NUM_SLICES_A) {
                PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
                cb_push_back(cb_quantized_slice_tmp, 1);
            } else {
                tile_regs_release();
            }
        }
    }
}

#if INLINE_SLICE_B
// Slices one K-block of raw FP32 B tiles in `cb_weight_raw` on-the-fly into `NUM_SLICES_B`
// 5-bit bf16 slices in `cb_weight_slices` (same `[slice, k_offset, col_offset]` layout as
// pre-sliced B), avoiding the separate `ozaki_slice_weight` DRAM round-trip.
template <uint32_t NUM_SLICES_B, uint32_t BITS_B = 5u>
static inline void slice_weight_block_inline(
    uint32_t cb_weight_raw,
    uint32_t cb_weight_slices,
    uint32_t raw_slot_tiles,
    uint32_t weight_slot_tiles,
    uint32_t k_block_tiles,
    uint32_t block_n_tiles) {
    cb_wait_front(cb_weight_raw, raw_slot_tiles);
    cb_reserve_back(cb_weight_slices, weight_slot_tiles);

    MATH((TTI_SFPCONFIG(0, kSfpConfigResetReg, 1)));
    reconfig_data_format_srca(cb_weight_raw);
#if TRANSPOSE_B
    transpose_init(cb_weight_raw);
#else
    copy_init(cb_weight_raw);
#endif
    pack_reconfig_data_format(cb_weight_slices);

    for (uint32_t k_offset = 0; k_offset < k_block_tiles; ++k_offset) {
        for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
            const uint32_t raw_idx = k_offset * block_n_tiles + col_offset;
            tile_regs_acquire();
#if TRANSPOSE_B
            transpose_tile(cb_weight_raw, raw_idx, 0);
#else
            copy_tile(cb_weight_raw, raw_idx, 0);
#endif
            OZ_COLMAX_BCAST_DST0();
            OZ_POW2_SCALE_DST0();
#if TRANSPOSE_B
            transpose_tile(cb_weight_raw, raw_idx, 0);
#else
            copy_tile(cb_weight_raw, raw_idx, 0);
#endif
            OZ_SLICE_B_POW2(NUM_SLICES_B, BITS_B);
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t slice_idx = 0; slice_idx < NUM_SLICES_B; ++slice_idx) {
                const uint32_t dest_slot = (slice_idx + 1u < NUM_SLICES_B) ? (3u + slice_idx) : 0u;
                const uint32_t dst_tile_idx = (slice_idx * k_block_tiles + k_offset) * block_n_tiles + col_offset;
                pack_tile<true>(dest_slot, cb_weight_slices, dst_tile_idx);
            }
            tile_regs_release();
        }
    }

    cb_push_back(cb_weight_slices, weight_slot_tiles);
    cb_pop_front(cb_weight_raw, raw_slot_tiles);
}
#endif

}  // namespace

void kernel_main() {
    // Contiguous range of flattened `(batch, m_block, n_block)` blocks assigned to this core.
    const uint32_t block_start = get_arg_val<uint32_t>(0);
    const uint32_t num_blocks = get_arg_val<uint32_t>(1);
    const uint32_t split_idx = get_arg_val<uint32_t>(2);

    // Shape, block tiling, and Ozaki slicing parameters.
    constexpr uint32_t m_tiles_total = get_compile_time_arg_val(0);
    constexpr uint32_t k_tiles_total = get_compile_time_arg_val(1);
    constexpr uint32_t n_tiles_total = get_compile_time_arg_val(2);
    constexpr uint32_t m_block_max_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t k_block_max_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t n_block_max_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t num_slice_pairs = get_compile_time_arg_val(6);
    constexpr uint32_t num_slices_a = get_compile_time_arg_val(7);
    constexpr uint32_t num_slices_b = get_compile_time_arg_val(8);
    constexpr uint32_t m_blocks = get_compile_time_arg_val(9);
    constexpr uint32_t n_blocks = get_compile_time_arg_val(10);

    // Ordered (A slice index, B slice index) pairs, sorted smallest-magnitude first for FP32 precision.
    static constexpr uint32_t pair_a_slice_idx[32] = {
        get_compile_time_arg_val(11), get_compile_time_arg_val(12), get_compile_time_arg_val(13),
        get_compile_time_arg_val(14), get_compile_time_arg_val(15), get_compile_time_arg_val(16),
        get_compile_time_arg_val(17), get_compile_time_arg_val(18), get_compile_time_arg_val(19),
        get_compile_time_arg_val(20), get_compile_time_arg_val(21), get_compile_time_arg_val(22),
        get_compile_time_arg_val(23), get_compile_time_arg_val(24), get_compile_time_arg_val(25),
        get_compile_time_arg_val(26), get_compile_time_arg_val(27), get_compile_time_arg_val(28),
        get_compile_time_arg_val(29), get_compile_time_arg_val(30), get_compile_time_arg_val(31),
        get_compile_time_arg_val(32), get_compile_time_arg_val(33), get_compile_time_arg_val(34),
        get_compile_time_arg_val(35), get_compile_time_arg_val(36), get_compile_time_arg_val(37),
        get_compile_time_arg_val(38), get_compile_time_arg_val(39), get_compile_time_arg_val(40),
        get_compile_time_arg_val(41), get_compile_time_arg_val(42),
    };
    static constexpr uint32_t pair_b_slice_idx[32] = {
        get_compile_time_arg_val(43), get_compile_time_arg_val(44), get_compile_time_arg_val(45),
        get_compile_time_arg_val(46), get_compile_time_arg_val(47), get_compile_time_arg_val(48),
        get_compile_time_arg_val(49), get_compile_time_arg_val(50), get_compile_time_arg_val(51),
        get_compile_time_arg_val(52), get_compile_time_arg_val(53), get_compile_time_arg_val(54),
        get_compile_time_arg_val(55), get_compile_time_arg_val(56), get_compile_time_arg_val(57),
        get_compile_time_arg_val(58), get_compile_time_arg_val(59), get_compile_time_arg_val(60),
        get_compile_time_arg_val(61), get_compile_time_arg_val(62), get_compile_time_arg_val(63),
        get_compile_time_arg_val(64), get_compile_time_arg_val(65), get_compile_time_arg_val(66),
        get_compile_time_arg_val(67), get_compile_time_arg_val(68), get_compile_time_arg_val(69),
        get_compile_time_arg_val(70), get_compile_time_arg_val(71), get_compile_time_arg_val(72),
        get_compile_time_arg_val(73), get_compile_time_arg_val(74),
    };
    constexpr uint32_t k_splits = get_compile_time_arg_val(75);

    // Circular buffer IDs matching OzakiMatmulStreamingProgramFactory.
    constexpr uint32_t cb_input_a = 0;              // FP32 A tiles for one row of the current K-block (NOC1)
    constexpr uint32_t cb_weight_slices = 1;        // Double-buffered bf16 B slices for current K-block
    constexpr uint32_t cb_a_slices = 2;             // bfp8_b A slices for one row of the current K-block
    constexpr uint32_t cb_bias_raw = 3;             // FP32 bias tiles for current block's N-range
    constexpr uint32_t cb_bias_broadcast = 4;       // Row-broadcast FP32 bias (when BIAS_IS_1ROW == 1)
#if INLINE_SLICE_B
    constexpr uint32_t cb_weight_raw = 5;           // Double-buffered raw FP32 B tiles (sliced inline into cb_weight_slices)
#endif
    constexpr uint32_t cb_residual = 10;            // FP32 residual tiles for current row
    constexpr uint32_t cb_quantized_slice_tmp = 12; // 4-tile bfp8_b bounce buffer for A-slicing subtraction
#if DUAL_NOC_A
    constexpr uint32_t cb_input_a_alt = 13;         // FP32 A tiles for odd rows (NOC0) when DUAL_NOC_A == 1
#endif
    constexpr uint32_t cb_accum = 14;               // Single-slot FP32 L1-acc buffer (when NEED_ACC && HAS_EPILOGUE)
    constexpr uint32_t cb_splitk_recv = 15;         // Double-buffered row receive CB for split-K reduction
    constexpr uint32_t cb_output = 16;              // FP32 output tiles written to DRAM by writer kernel

    // Fixed per-slot page counts shared with reader and writer kernels.
    constexpr uint32_t kWeightSlotTiles = num_slices_b * k_block_max_tiles * n_block_max_tiles;
#if INLINE_SLICE_B
    constexpr uint32_t kRawWeightSlotTiles = k_block_max_tiles * n_block_max_tiles;
#endif
    constexpr uint32_t kASlicesSlotTiles = num_slices_a * k_block_max_tiles;
    constexpr uint32_t kAccumBlockTiles = m_block_max_tiles * n_block_max_tiles;

#if HAS_BIAS && BIAS_IS_1ROW
    constexpr uint32_t cb_bias = cb_bias_broadcast;
#else
    constexpr uint32_t cb_bias = cb_bias_raw;
#endif

#if DIRECT_L1_ACC
    // No epilogue: hardware FP32 packer L1-accumulation writes directly into `cb_output`.
    constexpr uint32_t cb_k_accum_dst = cb_output;
#else
    // Epilogue enabled: accumulate partial sums into `cb_accum`, then run epilogue into `cb_output`.
    constexpr uint32_t cb_k_accum_dst = cb_accum;
#endif

    uint32_t k_split_start = 0;
    uint32_t k_split_len = k_tiles_total;
#if SPLIT_K
    const bool is_leader = (split_idx == 0);
    split_range(k_tiles_total, k_splits, split_idx, k_split_start, k_split_len);
#else
    (void)k_splits;
    (void)split_idx;
    (void)cb_splitk_recv;
    constexpr bool is_leader = true;
#endif
    const uint32_t k_split_end = k_split_start + k_split_len;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a_slices, cb_weight_slices, cb_output);
    MATH((TTI_SFPCONFIG(0, kSfpConfigResetReg, 1)));
    // Double-buffered Phase-1 A-slicing semaphores:
    //   UNPACK_MATH_DONE (max = 2): MATH <-> PACK handoff across the two 4-tile DEST halves.
    //   PACK_DONE (max = 15): hardware PACK -> UNPACK L1 completion signal.
    MATH((t6_semaphore_init(semaphore::UNPACK_MATH_DONE, 0, 2)));
    MATH((t6_semaphore_init(semaphore::PACK_DONE, 0, 15)));

    const uint32_t blocks_per_batch = m_blocks * n_blocks;
    for (uint32_t block_idx = block_start; block_idx < block_start + num_blocks; ++block_idx) {
        const uint32_t batch_idx = block_idx / blocks_per_batch;
        const uint32_t block_in_batch = block_idx - batch_idx * blocks_per_batch;
        const uint32_t m_block_idx = block_in_batch / n_blocks;
        const uint32_t n_block_idx = block_in_batch - m_block_idx * n_blocks;

        uint32_t m_tile_start = 0;
        uint32_t block_m_tiles = 0;
        uint32_t n_tile_start = 0;
        uint32_t block_n_tiles = 0;
        split_range(m_tiles_total, m_blocks, m_block_idx, m_tile_start, block_m_tiles);
        split_range(n_tiles_total, n_blocks, n_block_idx, n_tile_start, block_n_tiles);

#if HAS_BIAS
        if (is_leader) {
            // Bias is loaded per output block because consecutive blocks may span different batches or N-columns.
            cb_wait_front(cb_bias_raw, n_block_max_tiles);
#if BIAS_IS_1ROW
            cb_reserve_back(cb_bias_broadcast, n_block_max_tiles);
            for (uint32_t col_chunk_start = 0; col_chunk_start < block_n_tiles; col_chunk_start += kDestHalfTiles) {
                const uint32_t chunk_cols = min_u32(block_n_tiles - col_chunk_start, kDestHalfTiles);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_bias_raw);
                unary_bcast_init<BroadcastType::ROW>(cb_bias_raw);
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    unary_bcast<BroadcastType::ROW>(cb_bias_raw, col_chunk_start + col_offset, col_offset);
                }
                unary_bcast_uninit<BroadcastType::ROW>(cb_bias_raw);
                tile_regs_commit();

                tile_regs_wait();
                pack_reconfig_data_format(cb_bias_broadcast);
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    pack_tile<true>(col_offset, cb_bias_broadcast, col_chunk_start + col_offset);
                }
                tile_regs_release();
            }
            cb_push_back(cb_bias_broadcast, n_block_max_tiles);
            cb_pop_front(cb_bias_raw, n_block_max_tiles);
            cb_wait_front(cb_bias_broadcast, n_block_max_tiles);
#endif
        }
#endif

#if NEED_ACC
        // Match writer's per-(block, split) row rotation on TRANSPOSE_A (results pack to canonical row_offset).
#if TRANSPOSE_A
#if SPLIT_K
        const uint32_t row_rot = (block_idx * k_splits + split_idx) % block_m_tiles;
#else
        const uint32_t row_rot = block_idx % block_m_tiles;
#endif
#else
        constexpr uint32_t row_rot = 0u;
#endif
        // =========================================================================
        // Multi-K-block / Split-K path: accumulate across K using hardware FP32 L1-acc
        // =========================================================================
        // Reserve the single-slot `(m_block_max_tiles x n_block_max_tiles)` accumulation buffer once
        // for all K-blocks (and split-K peer reduction on leader).
        cb_reserve_back(cb_k_accum_dst, kAccumBlockTiles);

        for (uint32_t k_tile_start = k_split_start; k_tile_start < k_split_end; k_tile_start += k_block_max_tiles) {
            const uint32_t k_block_tiles = min_u32(k_split_end - k_tile_start, k_block_max_tiles);
            const bool is_first_k_block = (k_tile_start == k_split_start);

#if INLINE_SLICE_B
            slice_weight_block_inline<num_slices_b>(
                cb_weight_raw, cb_weight_slices, kRawWeightSlotTiles, kWeightSlotTiles, k_block_tiles, block_n_tiles);
#endif
            cb_wait_front(cb_weight_slices, kWeightSlotTiles);

            for (uint32_t row_iter = 0; row_iter < block_m_tiles; ++row_iter) {
                const uint32_t row_sum = row_iter + row_rot;
                const uint32_t row_offset = (row_sum >= block_m_tiles) ? (row_sum - block_m_tiles) : row_sum;
#if DUAL_NOC_A
                const uint32_t cb_cur_a = (row_iter & 1u) ? cb_input_a_alt : cb_input_a;
#else
                constexpr uint32_t cb_cur_a = cb_input_a;
#endif
                // Phase 1: slice FP32 A row-segment into `num_slices_a` bfp8_b slices.
                cb_wait_front(cb_cur_a, k_block_max_tiles);
                cb_reserve_back(cb_a_slices, kASlicesSlotTiles);
                slice_input_row_to_bfp8<num_slices_a>(
                    cb_cur_a, cb_a_slices, cb_quantized_slice_tmp, k_block_tiles);
                cb_push_back(cb_a_slices, kASlicesSlotTiles);
                cb_pop_front(cb_cur_a, k_block_max_tiles);

                // Phase 2: pair matmuls across all `block_n_tiles <= 8` columns in full FP32 DEST.
                cb_wait_front(cb_a_slices, kASlicesSlotTiles);
                tile_regs_acquire();
                reconfig_data_format<SrcOrder::Reverse>(cb_a_slices, cb_weight_slices);
                matmul_block_init<true>(cb_a_slices, cb_weight_slices, 0, block_n_tiles, 1, k_block_tiles);
                for (uint32_t pair_idx = 0; pair_idx < num_slice_pairs; ++pair_idx) {
                    const uint32_t a_tile_offset = pair_a_slice_idx[pair_idx] * k_block_tiles;
                    const uint32_t weight_tile_offset = (pair_b_slice_idx[pair_idx] * k_block_tiles) * block_n_tiles;
                    matmul_block_k<true>(
                        cb_a_slices,
                        cb_weight_slices,
                        a_tile_offset,
                        weight_tile_offset,
                        0,
                        false,
                        block_n_tiles,
                        1,
                        k_block_tiles,
                        k_block_tiles,
                        block_n_tiles);
                }
                tile_regs_commit();

                // Pack to `cb_k_accum_dst`: overwrite on first K-block, hardware FP32 L1-add on K-blocks > 0.
                // Always disable L1-acc immediately afterward so the next row's bfp8_b A-slice pack overwrites.
                tile_regs_wait();
                pack_reconfig_data_format(cb_k_accum_dst);
                if (!is_first_k_block) {
                    pack_reconfig_l1_acc(1);
                }
                for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                    pack_tile<true>(col_offset, cb_k_accum_dst, row_offset * block_n_tiles + col_offset);
                }
                if (!is_first_k_block) {
                    pack_reconfig_l1_acc(0);
                }
                tile_regs_release();
                cb_pop_front(cb_a_slices, kASlicesSlotTiles);
            }

            cb_pop_front(cb_weight_slices, kWeightSlotTiles);
        }

#if SPLIT_K
        if (is_leader) {
            // Leader: reduce each worker's FP32 partial rows from `cb_splitk_recv` into `cb_k_accum_dst`
            // via hardware packer FP32 L1-accumulation.
            for (uint32_t peer = 1; peer < k_splits; ++peer) {
                for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
                    cb_wait_front(cb_splitk_recv, n_block_max_tiles);
                    tile_regs_acquire();
                    reconfig_data_format_srca(cb_splitk_recv);
                    copy_init(cb_splitk_recv);
                    for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                        copy_tile(cb_splitk_recv, col_offset, col_offset);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_k_accum_dst);
                    pack_reconfig_l1_acc(1);
                    for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                        pack_tile<true>(col_offset, cb_k_accum_dst, row_offset * block_n_tiles + col_offset);
                    }
                    pack_reconfig_l1_acc(0);
                    tile_regs_release();
                    cb_pop_front(cb_splitk_recv, n_block_max_tiles);
                }
            }
        }
#endif

        cb_push_back(cb_k_accum_dst, kAccumBlockTiles);

#if SPLIT_K
        if (!is_leader) {
            // Workers published their partial sum in `cb_k_accum_dst` (consumed by worker writer); skip epilogue.
            continue;
        }
#endif

#if !DIRECT_L1_ACC
        // Epilogue pass over the completed `(block_m_tiles x block_n_tiles)` partial sums in `cb_accum`.
        // Processed in 4-column chunks so DEST[0..3] hold results and DEST[4..7] hold bias/residual.
        cb_wait_front(cb_accum, kAccumBlockTiles);
        for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
#if HAS_RESID
            cb_wait_front(cb_residual, n_block_max_tiles);
#endif
            cb_reserve_back(cb_output, n_block_max_tiles);

            for (uint32_t col_chunk_start = 0; col_chunk_start < block_n_tiles; col_chunk_start += kDestHalfTiles) {
                const uint32_t chunk_cols = min_u32(block_n_tiles - col_chunk_start, kDestHalfTiles);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_accum);
                copy_init(cb_accum);
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    copy_tile(cb_accum, row_offset * block_n_tiles + col_chunk_start + col_offset, col_offset);
                }
#if HAS_BIAS
                reconfig_data_format_srca(cb_bias);
                copy_init(cb_bias);
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    copy_tile(cb_bias, col_chunk_start + col_offset, kDestHalfTiles + col_offset);
                }
                OZ_CFG_ADD();
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    OZ_BINOP_D(col_offset, kDestHalfStride, false);
                }
#endif
#if HAS_GELU
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    OZ_GELU3_TILE(col_offset);
                }
#endif
#if HAS_RESID
                reconfig_data_format_srca(cb_residual);
                copy_init(cb_residual);
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    copy_tile(cb_residual, col_chunk_start + col_offset, kDestHalfTiles + col_offset);
                }
#if !HAS_BIAS || HAS_GELU
                OZ_CFG_ADD();
#endif
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    OZ_BINOP_D(col_offset, kDestHalfStride, false);
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_output);
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    pack_tile<true>(col_offset, cb_output, col_chunk_start + col_offset);
                }
                tile_regs_release();
            }

            cb_push_back(cb_output, n_block_max_tiles);
#if HAS_RESID
            cb_pop_front(cb_residual, n_block_max_tiles);
#endif
        }
        cb_pop_front(cb_accum, kAccumBlockTiles);
#endif

#else
        // =========================================================================
        // Single-K-block path (k_tiles_total <= k_block_max_tiles, SPLIT_K == 0): inline epilogue
        // =========================================================================
        // No L1 accumulation needed; when HAS_EPILOGUE == 1 the planner guarantees `block_n_tiles <= 4`
        // so DEST[0..3] hold matmul outputs while DEST[4..7] serve as the bias/residual scratch buffer.
#if INLINE_SLICE_B
        slice_weight_block_inline<num_slices_b>(
            cb_weight_raw, cb_weight_slices, kRawWeightSlotTiles, kWeightSlotTiles, k_tiles_total, block_n_tiles);
#endif
        cb_wait_front(cb_weight_slices, kWeightSlotTiles);

        for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
            cb_wait_front(cb_input_a, k_block_max_tiles);
            cb_reserve_back(cb_a_slices, kASlicesSlotTiles);
            slice_input_row_to_bfp8<num_slices_a>(cb_input_a, cb_a_slices, cb_quantized_slice_tmp, k_tiles_total);
            cb_push_back(cb_a_slices, kASlicesSlotTiles);
            cb_pop_front(cb_input_a, k_block_max_tiles);

            cb_wait_front(cb_a_slices, kASlicesSlotTiles);
#if HAS_RESID
            cb_wait_front(cb_residual, n_block_max_tiles);
#endif
            cb_reserve_back(cb_output, n_block_max_tiles);

            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(cb_a_slices, cb_weight_slices);
            matmul_block_init<true>(cb_a_slices, cb_weight_slices, 0, block_n_tiles, 1, k_tiles_total);
            for (uint32_t pair_idx = 0; pair_idx < num_slice_pairs; ++pair_idx) {
                const uint32_t a_tile_offset = pair_a_slice_idx[pair_idx] * k_tiles_total;
                const uint32_t weight_tile_offset = (pair_b_slice_idx[pair_idx] * k_tiles_total) * block_n_tiles;
                matmul_block_k<true>(
                    cb_a_slices,
                    cb_weight_slices,
                    a_tile_offset,
                    weight_tile_offset,
                    0,
                    false,
                    block_n_tiles,
                    1,
                    k_tiles_total,
                    k_tiles_total,
                    block_n_tiles);
            }
#if HAS_BIAS
            reconfig_data_format_srca(cb_bias);
            copy_init(cb_bias);
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                copy_tile(cb_bias, col_offset, kDestHalfTiles + col_offset);
            }
            OZ_CFG_ADD();
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                OZ_BINOP_D(col_offset, kDestHalfStride, false);
            }
#endif
#if HAS_GELU
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                OZ_GELU3_TILE(col_offset);
            }
#endif
#if HAS_RESID
            reconfig_data_format_srca(cb_residual);
            copy_init(cb_residual);
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                copy_tile(cb_residual, col_offset, kDestHalfTiles + col_offset);
            }
#if !HAS_BIAS || HAS_GELU
            OZ_CFG_ADD();
#endif
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                OZ_BINOP_D(col_offset, kDestHalfStride, false);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_output);
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                pack_tile<true>(col_offset, cb_output, col_offset);
            }
            tile_regs_release();

            cb_push_back(cb_output, n_block_max_tiles);
#if HAS_RESID
            cb_pop_front(cb_residual, n_block_max_tiles);
#endif
            cb_pop_front(cb_a_slices, kASlicesSlotTiles);
        }
        cb_pop_front(cb_weight_slices, kWeightSlotTiles);
#endif

#if HAS_BIAS
        cb_pop_front(cb_bias, n_block_max_tiles);
#endif
    }
}
