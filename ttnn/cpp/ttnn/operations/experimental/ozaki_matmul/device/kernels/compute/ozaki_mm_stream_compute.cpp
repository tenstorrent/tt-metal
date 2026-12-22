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
#include "api/dataflow/dataflow_buffer.h"
#include "../ozaki_sfpu_helpers.hpp"

namespace {

constexpr uint32_t kDestHalfTiles = 4u;         // Half of the 8 FP32 DEST registers (DEST[0..3] vs DEST[4..7])
constexpr int kDestHalfStride = 4;              // Tile stride passed to OZ_BINOP_D between the two DEST halves
constexpr uint32_t kPingPongTilesPerHalf = 2u;  // 2 residual + 2 prev-slice tiles occupy one 4-tile DEST half
constexpr uint32_t kPingPongMinTiles = 3u;      // Need >= 3 tiles to occupy both DEST halves
constexpr uint32_t kNumDestHalves = 2u;
constexpr uint32_t kWeightSliceNonFinalDestBase = 3u;  // OZ_SLICE_B_POW2 stores non-final slices in DEST[3 + slice]
constexpr uint32_t kSfpConfigResetReg = 0xFu;

static inline uint32_t min_u32(uint32_t lhs, uint32_t rhs) {
    if (lhs < rhs) {
        return lhs;
    }
    return rhs;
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
// `semaphore::UNPACK_MATH_DONE` (max = 2) so TRISC_PACK overlaps 100% with TRISC_UNPACK + TRISC_MATH.
template <uint32_t NUM_SLICES_A, typename TmpDfb>
static inline void slice_input_row_to_bfp8(
    uint32_t cb_input_a, uint32_t cb_a_slices, TmpDfb& quantized_slice_tmp, uint32_t k_tiles_in_block) {
    constexpr uint32_t math_to_pack_semaphore = semaphore::UNPACK_MATH_DONE;
    constexpr uint32_t pack_to_unpack_semaphore = semaphore::PACK_DONE;
    pack_reconfig_data_format(cb_a_slices);

    uint32_t k_group_start = 0;
    if (k_tiles_in_block >= kPingPongMinTiles) {
        tile_regs_acquire();
        for (; k_group_start + kPingPongTilesPerHalf < k_tiles_in_block; k_group_start += kDestHalfTiles) {
            const uint32_t first_half_tile_count = kPingPongTilesPerHalf;
            const uint32_t second_half_tile_count =
                min_u32(k_tiles_in_block - k_group_start - kPingPongTilesPerHalf, kPingPongTilesPerHalf);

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

                for (uint32_t dest_half_idx = 0; dest_half_idx < kNumDestHalves; ++dest_half_idx) {
                    uint32_t half_tile_count = first_half_tile_count;
                    if (dest_half_idx != 0u) {
                        half_tile_count = second_half_tile_count;
                    }
                    const uint32_t dest_half_base = dest_half_idx * kDestHalfTiles;
                    const uint32_t k_tile_base = k_group_start + dest_half_idx * kPingPongTilesPerHalf;

                    if (slice_idx == 0) {
                        MATH((TTI_SEMWAIT(
                            p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                            semaphore::t6_sem(math_to_pack_semaphore),
                            p_stall::STALL_ON_MAX)));
#if TRANSPOSE_A
                        for (uint32_t tile_offset = 0; tile_offset < half_tile_count; ++tile_offset) {
                            transpose_tile(cb_input_a, k_tile_base + tile_offset, dest_half_base + tile_offset);
                        }
#else
                        for (uint32_t tile_offset = 0; tile_offset < half_tile_count; ++tile_offset) {
                            copy_tile(cb_input_a, k_tile_base + tile_offset, dest_half_base + tile_offset);
                        }
#endif
                        MATH((t6_semaphore_post<p_stall::MATH>(math_to_pack_semaphore)));
                    } else {
                        UNPACK((TTI_SEMWAIT(
                            p_stall::STALL_UNPACK | p_stall::STALL_SYNC,
                            semaphore::t6_sem(pack_to_unpack_semaphore),
                            p_stall::STALL_ON_ZERO)));
                        UNPACK((t6_semaphore_get<p_stall::NONE>(pack_to_unpack_semaphore)));
                        MATH((TTI_SEMWAIT(
                            p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                            semaphore::t6_sem(math_to_pack_semaphore),
                            p_stall::STALL_ON_MAX)));
                        const uint32_t prev_slice_tile_base = (slice_idx - 1u) * k_tiles_in_block + k_tile_base;
                        for (uint32_t tile_offset = 0; tile_offset < half_tile_count; ++tile_offset) {
                            copy_tile(
                                cb_a_slices,
                                prev_slice_tile_base + tile_offset,
                                dest_half_base + kPingPongTilesPerHalf + tile_offset);
                        }
                        if (k_group_start == 0 && slice_idx == 1 && dest_half_idx == 0) {
                            OZ_CFG_SUB();
                            OZ_LOAD_BINOP_REPLAY(2, false);
                        }
                        for (uint32_t tile_offset = 0; tile_offset < half_tile_count; ++tile_offset) {
                            // DEST[dest_half_base + tile_offset] -= DEST[dest_half_base + 2 + tile_offset]
                            OZ_BINOP_D_FAST(dest_half_base + tile_offset);
                        }
                        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                        MATH((t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(math_to_pack_semaphore)));
                    }

                    PACK((TTI_SEMWAIT(
                        p_stall::STALL_TDMA | p_stall::STALL_THCON | p_stall::STALL_SYNC,
                        semaphore::t6_sem(math_to_pack_semaphore),
                        p_stall::STALL_ON_ZERO)));
                    const uint32_t cur_slice_tile_base = slice_idx * k_tiles_in_block + k_tile_base;
                    for (uint32_t tile_offset = 0; tile_offset < half_tile_count; ++tile_offset) {
                        pack_tile<true>(dest_half_base + tile_offset, cb_a_slices, cur_slice_tile_base + tile_offset);
                    }
                    if (slice_idx + 1 < NUM_SLICES_A) {
                        PACK((t6_semaphore_post<p_stall::PACK>(pack_to_unpack_semaphore)));
                    }
                    PACK((t6_semaphore_get<p_stall::PACK>(math_to_pack_semaphore)));
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }

    if (k_group_start < k_tiles_in_block) {
        // Tail of 1 or 2 tiles: single-half SyncFull fallback.
        const uint32_t tail_tile_count = k_tiles_in_block - k_group_start;
        for (uint32_t slice_idx = 0; slice_idx < NUM_SLICES_A; ++slice_idx) {
            if (slice_idx > 0) {
                quantized_slice_tmp.wait_front(1);
            }
            tile_regs_acquire();
            if (slice_idx == 0) {
                reconfig_data_format_srca(cb_input_a);
#if TRANSPOSE_A
                transpose_init(cb_input_a);
                for (uint32_t tile_offset = 0; tile_offset < tail_tile_count; ++tile_offset) {
                    transpose_tile(cb_input_a, k_group_start + tile_offset, tile_offset);
                }
#else
                copy_init(cb_input_a);
                for (uint32_t tile_offset = 0; tile_offset < tail_tile_count; ++tile_offset) {
                    copy_tile(cb_input_a, k_group_start + tile_offset, tile_offset);
                }
#endif
            } else {
                if (slice_idx == 1) {
                    reconfig_data_format_srca(cb_a_slices);
                    copy_init(cb_a_slices);
                    OZ_CFG_SUB();
                    OZ_LOAD_BINOP_REPLAY(2, false);
                }
                const uint32_t prev_slice_tile_base = (slice_idx - 1u) * k_tiles_in_block + k_group_start;
                for (uint32_t tile_offset = 0; tile_offset < tail_tile_count; ++tile_offset) {
                    copy_tile(cb_a_slices, prev_slice_tile_base + tile_offset, kPingPongTilesPerHalf + tile_offset);
                }
                for (uint32_t tile_offset = 0; tile_offset < tail_tile_count; ++tile_offset) {
                    OZ_BINOP_D_FAST(tile_offset);
                }
            }
            tile_regs_commit();
            if (slice_idx > 0) {
                quantized_slice_tmp.pop_front(1);
            }
            if (slice_idx + 1 < NUM_SLICES_A) {
                quantized_slice_tmp.reserve_back(1);
            }
            tile_regs_wait();
            const uint32_t cur_slice_tile_base = slice_idx * k_tiles_in_block + k_group_start;
            for (uint32_t tile_offset = 0; tile_offset < tail_tile_count; ++tile_offset) {
                pack_tile<true>(tile_offset, cb_a_slices, cur_slice_tile_base + tile_offset);
            }
            if (slice_idx + 1 < NUM_SLICES_A) {
                PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
                quantized_slice_tmp.push_back(1);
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
template <uint32_t NUM_SLICES_B, uint32_t cb_weight_raw, uint32_t cb_weight_slices, typename RawDfb, typename SlicesDfb>
static inline void slice_weight_block_inline(
    RawDfb& weight_raw,
    SlicesDfb& weight_slices,
    uint32_t raw_slot_tiles,
    uint32_t weight_slot_tiles,
    uint32_t k_block_tiles,
    uint32_t block_n_tiles) {
    constexpr uint32_t BITS_B = 5u;
    weight_raw.wait_front(raw_slot_tiles);
    weight_slices.reserve_back(weight_slot_tiles);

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
            const uint32_t raw_weight_tile_idx = k_offset * block_n_tiles + col_offset;
            tile_regs_acquire();
#if TRANSPOSE_B
            transpose_tile(cb_weight_raw, raw_weight_tile_idx, 0);
#else
            copy_tile(cb_weight_raw, raw_weight_tile_idx, 0);
#endif
            OZ_COLMAX_BCAST_DST0();
            OZ_POW2_SCALE_DST0();
#if TRANSPOSE_B
            transpose_tile(cb_weight_raw, raw_weight_tile_idx, 0);
#else
            copy_tile(cb_weight_raw, raw_weight_tile_idx, 0);
#endif
            OZ_SLICE_B_POW2(NUM_SLICES_B, BITS_B);
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t slice_idx = 0; slice_idx < NUM_SLICES_B; ++slice_idx) {
                uint32_t dest_tile_slot = 0u;
                if (slice_idx + 1u < NUM_SLICES_B) {
                    dest_tile_slot = kWeightSliceNonFinalDestBase + slice_idx;
                }
                const uint32_t sliced_weight_tile_idx =
                    (slice_idx * k_block_tiles + k_offset) * block_n_tiles + col_offset;
                pack_tile<true>(dest_tile_slot, cb_weight_slices, sliced_weight_tile_idx);
            }
            tile_regs_release();
        }
    }

    weight_slices.push_back(weight_slot_tiles);
    weight_raw.pop_front(raw_slot_tiles);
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

    DataflowBuffer input_a_cb(cb_input_a);
    DataflowBuffer weight_slices_cb(cb_weight_slices);
    DataflowBuffer a_slices_cb(cb_a_slices);
    DataflowBuffer quantized_slice_tmp_cb(cb_quantized_slice_tmp);
    DataflowBuffer output_cb(cb_output);
#if INLINE_SLICE_B
    DataflowBuffer weight_raw_cb(cb_weight_raw);
#endif
#if DUAL_NOC_A
    DataflowBuffer input_a_alt_cb(cb_input_a_alt);
#endif
#if HAS_BIAS
    DataflowBuffer bias_raw_cb(cb_bias_raw);
#if BIAS_IS_1ROW
    DataflowBuffer bias_broadcast_cb(cb_bias_broadcast);
    DataflowBuffer& bias_cb = bias_broadcast_cb;
#else
    DataflowBuffer& bias_cb = bias_raw_cb;
#endif
#endif
#if HAS_RESID
    DataflowBuffer residual_cb(cb_residual);
#endif
#if NEED_ACC
#if DIRECT_L1_ACC
    DataflowBuffer& k_accum_dst_cb = output_cb;
#else
    DataflowBuffer accum_cb(cb_accum);
    DataflowBuffer& k_accum_dst_cb = accum_cb;
#endif
#endif
#if SPLIT_K
    DataflowBuffer splitk_recv_cb(cb_splitk_recv);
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
            bias_raw_cb.wait_front(n_block_max_tiles);
#if BIAS_IS_1ROW
            bias_broadcast_cb.reserve_back(n_block_max_tiles);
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
            bias_broadcast_cb.push_back(n_block_max_tiles);
            bias_raw_cb.pop_front(n_block_max_tiles);
            bias_broadcast_cb.wait_front(n_block_max_tiles);
#endif
        }
#endif

#if NEED_ACC
        // Match writer's per-(block, split) row rotation on TRANSPOSE_A (results pack to canonical row_offset).
#if TRANSPOSE_A
#if SPLIT_K
        const uint32_t row_rotation_offset = (block_idx * k_splits + split_idx) % block_m_tiles;
#else
        const uint32_t row_rotation_offset = block_idx % block_m_tiles;
#endif
#else
        constexpr uint32_t row_rotation_offset = 0u;
#endif
        // =========================================================================
        // Multi-K-block / Split-K path: accumulate across K using hardware FP32 L1-acc
        // =========================================================================
        // Reserve the single-slot `(m_block_max_tiles x n_block_max_tiles)` accumulation buffer once
        // for all K-blocks (and split-K peer reduction on leader).
        k_accum_dst_cb.reserve_back(kAccumBlockTiles);

        for (uint32_t k_tile_start = k_split_start; k_tile_start < k_split_end; k_tile_start += k_block_max_tiles) {
            const uint32_t k_block_tiles = min_u32(k_split_end - k_tile_start, k_block_max_tiles);
            const bool is_first_k_block = (k_tile_start == k_split_start);

#if INLINE_SLICE_B
            slice_weight_block_inline<num_slices_b, cb_weight_raw, cb_weight_slices>(
                weight_raw_cb, weight_slices_cb, kRawWeightSlotTiles, kWeightSlotTiles, k_block_tiles, block_n_tiles);
#endif
            weight_slices_cb.wait_front(kWeightSlotTiles);

            for (uint32_t row_iter = 0; row_iter < block_m_tiles; ++row_iter) {
                const uint32_t rotated_row_index = row_iter + row_rotation_offset;
                uint32_t row_offset = rotated_row_index;
                if (rotated_row_index >= block_m_tiles) {
                    row_offset = rotated_row_index - block_m_tiles;
                }
#if DUAL_NOC_A
                const bool odd_row = (row_iter & 1u) != 0u;
                const uint32_t cb_current_input_a = odd_row ? cb_input_a_alt : cb_input_a;
                // Calls on each DFB (not through a pointer) keep their ids compile-time constants.
                if (odd_row) {
                    input_a_alt_cb.wait_front(k_block_max_tiles);
                } else {
                    input_a_cb.wait_front(k_block_max_tiles);
                }
#else
                constexpr uint32_t cb_current_input_a = cb_input_a;
                input_a_cb.wait_front(k_block_max_tiles);
#endif
                // Phase 1: slice FP32 A row-segment into `num_slices_a` bfp8_b slices.
                a_slices_cb.reserve_back(kASlicesSlotTiles);
                slice_input_row_to_bfp8<num_slices_a>(
                    cb_current_input_a, cb_a_slices, quantized_slice_tmp_cb, k_block_tiles);
                a_slices_cb.push_back(kASlicesSlotTiles);
#if DUAL_NOC_A
                if (odd_row) {
                    input_a_alt_cb.pop_front(k_block_max_tiles);
                } else {
                    input_a_cb.pop_front(k_block_max_tiles);
                }
#else
                input_a_cb.pop_front(k_block_max_tiles);
#endif

                // Phase 2: pair matmuls across all `block_n_tiles <= 8` columns in full FP32 DEST.
                a_slices_cb.wait_front(kASlicesSlotTiles);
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
                a_slices_cb.pop_front(kASlicesSlotTiles);
            }

            weight_slices_cb.pop_front(kWeightSlotTiles);
        }

#if SPLIT_K
        if (is_leader) {
            // Leader: reduce each worker's FP32 partial rows from `cb_splitk_recv` into `cb_k_accum_dst`
            // via hardware packer FP32 L1-accumulation.
            for (uint32_t worker_split_idx = 1; worker_split_idx < k_splits; ++worker_split_idx) {
                for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
                    splitk_recv_cb.wait_front(n_block_max_tiles);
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
                    splitk_recv_cb.pop_front(n_block_max_tiles);
                }
            }
        }
#endif

        k_accum_dst_cb.push_back(kAccumBlockTiles);

#if SPLIT_K
        if (!is_leader) {
            // Workers published their partial sum in `cb_k_accum_dst` (consumed by worker writer); skip epilogue.
            continue;
        }
#endif

#if !DIRECT_L1_ACC
        // Epilogue pass over the completed `(block_m_tiles x block_n_tiles)` partial sums in `cb_accum`.
        // Processed in 4-column chunks so DEST[0..3] hold results and DEST[4..7] hold bias/residual.
        accum_cb.wait_front(kAccumBlockTiles);
        for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
#if HAS_RESID
            residual_cb.wait_front(n_block_max_tiles);
#endif
            output_cb.reserve_back(n_block_max_tiles);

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

            output_cb.push_back(n_block_max_tiles);
#if HAS_RESID
            residual_cb.pop_front(n_block_max_tiles);
#endif
        }
        accum_cb.pop_front(kAccumBlockTiles);
#endif

#else
        // =========================================================================
        // Single-K-block path (k_tiles_total <= k_block_max_tiles, SPLIT_K == 0): inline epilogue
        // =========================================================================
        // No L1 accumulation needed; when HAS_EPILOGUE == 1 the planner guarantees `block_n_tiles <= 4`
        // so DEST[0..3] hold matmul outputs while DEST[4..7] serve as the bias/residual scratch buffer.
#if INLINE_SLICE_B
        slice_weight_block_inline<num_slices_b, cb_weight_raw, cb_weight_slices>(
            weight_raw_cb, weight_slices_cb, kRawWeightSlotTiles, kWeightSlotTiles, k_tiles_total, block_n_tiles);
#endif
        weight_slices_cb.wait_front(kWeightSlotTiles);

        for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
            input_a_cb.wait_front(k_block_max_tiles);
            a_slices_cb.reserve_back(kASlicesSlotTiles);
            slice_input_row_to_bfp8<num_slices_a>(cb_input_a, cb_a_slices, quantized_slice_tmp_cb, k_tiles_total);
            a_slices_cb.push_back(kASlicesSlotTiles);
            input_a_cb.pop_front(k_block_max_tiles);

            a_slices_cb.wait_front(kASlicesSlotTiles);
#if HAS_RESID
            residual_cb.wait_front(n_block_max_tiles);
#endif
            output_cb.reserve_back(n_block_max_tiles);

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

            output_cb.push_back(n_block_max_tiles);
#if HAS_RESID
            residual_cb.pop_front(n_block_max_tiles);
#endif
            a_slices_cb.pop_front(kASlicesSlotTiles);
        }
        weight_slices_cb.pop_front(kWeightSlotTiles);
#endif

#if HAS_BIAS
        bias_cb.pop_front(n_block_max_tiles);
#endif
    }
}
