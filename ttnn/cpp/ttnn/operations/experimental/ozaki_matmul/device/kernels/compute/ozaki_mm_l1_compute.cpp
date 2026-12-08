// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute kernel for L1-resident Blackhole FP32 Ozaki matrix multiplication:
//   O = activation(A * B + bias) + residual
//
// How the Ozaki scheme achieves FP32 accuracy on LoFi matrix hardware:
//   - Weight matrix B has already been decomposed offline/on-device into `num_slices_b`
//     5-bit bfloat16 slices (with exact power-of-two per-column scales folded in) and
//     pinned in L1 (`cb_weight_slices`) for the duration of the kernel.
//   - For each row of 32x32 tiles of A, this kernel runs two phases:
//       Phase 1 (On-the-fly A slicing): splits FP32 tiles of A into `num_slices_a`
//         7-bit bfp8_b slices using the hardware packer as a quantizer, keeping the
//         running FP32 residual in DEST registers across slices so no extra L1 round-trip
//         is needed for the residual.
//       Phase 2 (Pair matmuls + fused epilogue): accumulates selected (a_slice, b_slice)
//         LoFi matmul products into FP32 DEST registers (ordered smallest-magnitude first
//         to minimize rounding error), then optionally adds bias, runs exact-FP32 SFPU
//         GELU, adds residual, and packs FP32 output tiles.
//
// Compile-time feature flags (set by OzakiMatmulL1ResidentProgramFactory):
//   USE_KSPLIT   - Multiple cores in a row-group split Phase 1 along K: each core slices
//                  only `k_tiles_to_slice` tiles into `cb_a_slices_local`, and the dataflow
//                  kernels gather all slices into `cb_a_slices_all` before Phase 2.
//   HAS_BIAS     - Add bias tensor to matmul output before activation.
//   BIAS_IS_1ROW - Bias has a single logical row (broadcast row 0 to all 32 rows once up front).
//   HAS_GELU     - Apply exact-FP32 SFPU GELU after matmul (+ optional bias).
//   HAS_RESID    - Add FP32 residual tensor after activation.
//   USE_LINOVL   - Pipeline Phase 2 when HAS_GELU && !HAS_RESID: split the 8 FP32 DEST
//                  registers into two 4-tile halves (0..3 and 4..7) so the pack thread
//                  (`TRISC_PACK`) runs SFPU GELU + pack on one half while the math thread
//                  (`TRISC_MATH`) computes the next chunk's matmuls on the other half.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "../ozaki_sfpu_helpers.hpp"

void kernel_main() {
    // Per-core workload assigned by the host program factory (in 32x32 tiles).
    const uint32_t num_row_tiles = get_arg_val<uint32_t>(0);  // M-dimension tile rows on this core
    const uint32_t num_col_tiles = get_arg_val<uint32_t>(1);  // N-dimension tile columns on this core

    // Shape and Ozaki slicing parameters shared across all cores.
    constexpr uint32_t k_tiles_total = get_compile_time_arg_val(0);     // Full K dimension in tiles
    constexpr uint32_t num_slice_pairs = get_compile_time_arg_val(1);   // Number of (a_slice, b_slice) products
    constexpr uint32_t num_slices_a = get_compile_time_arg_val(2);      // Number of bfp8_b slices for A (default 4)
    constexpr uint32_t k_tiles_to_slice = get_compile_time_arg_val(3);  // K tiles sliced by this core (== k_tiles_total unless USE_KSPLIT)

    // Ordered list of (A slice index, B slice index) pairs to multiply and accumulate.
    // The host orders pairs from smallest to largest magnitude so small terms are not lost
    // during FP32 DEST accumulation. Unused trailing entries (index >= num_slice_pairs) are 0.
    static constexpr uint32_t pair_a_slice_idx[32] = {
        get_compile_time_arg_val(4),  get_compile_time_arg_val(5),  get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),  get_compile_time_arg_val(8),  get_compile_time_arg_val(9),
        get_compile_time_arg_val(10), get_compile_time_arg_val(11), get_compile_time_arg_val(12),
        get_compile_time_arg_val(13), get_compile_time_arg_val(14), get_compile_time_arg_val(15),
        get_compile_time_arg_val(16), get_compile_time_arg_val(17), get_compile_time_arg_val(18),
        get_compile_time_arg_val(19), get_compile_time_arg_val(20), get_compile_time_arg_val(21),
        get_compile_time_arg_val(22), get_compile_time_arg_val(23), get_compile_time_arg_val(24),
        get_compile_time_arg_val(25), get_compile_time_arg_val(26), get_compile_time_arg_val(27),
        get_compile_time_arg_val(28), get_compile_time_arg_val(29), get_compile_time_arg_val(30),
        get_compile_time_arg_val(31), get_compile_time_arg_val(32), get_compile_time_arg_val(33),
        get_compile_time_arg_val(34), get_compile_time_arg_val(35),
    };
    static constexpr uint32_t pair_b_slice_idx[32] = {
        get_compile_time_arg_val(36), get_compile_time_arg_val(37), get_compile_time_arg_val(38),
        get_compile_time_arg_val(39), get_compile_time_arg_val(40), get_compile_time_arg_val(41),
        get_compile_time_arg_val(42), get_compile_time_arg_val(43), get_compile_time_arg_val(44),
        get_compile_time_arg_val(45), get_compile_time_arg_val(46), get_compile_time_arg_val(47),
        get_compile_time_arg_val(48), get_compile_time_arg_val(49), get_compile_time_arg_val(50),
        get_compile_time_arg_val(51), get_compile_time_arg_val(52), get_compile_time_arg_val(53),
        get_compile_time_arg_val(54), get_compile_time_arg_val(55), get_compile_time_arg_val(56),
        get_compile_time_arg_val(57), get_compile_time_arg_val(58), get_compile_time_arg_val(59),
        get_compile_time_arg_val(60), get_compile_time_arg_val(61), get_compile_time_arg_val(62),
        get_compile_time_arg_val(63), get_compile_time_arg_val(64), get_compile_time_arg_val(65),
        get_compile_time_arg_val(66), get_compile_time_arg_val(67),
    };
    constexpr uint32_t max_col_tiles = get_compile_time_arg_val(68);
    constexpr uint32_t m_block_tiles = get_compile_time_arg_val(69);

    // Circular buffer (L1 FIFO) IDs matching OzakiMatmulL1ResidentProgramFactory.
    constexpr uint32_t cb_input_a = 0;              // FP32 input A tiles (one row-segment per iteration)
    constexpr uint32_t cb_weight_slices = 1;        // Pre-sliced bfloat16 B tiles, pinned in L1 for the whole op
    constexpr uint32_t cb_a_slices_all = 2;         // Complete set of bfp8_b A slices [num_slices_a, k_tiles_total]
    constexpr uint32_t cb_bias_raw = 3;             // FP32 bias tiles loaded from DRAM
    constexpr uint32_t cb_bias_broadcast = 4;       // Row-broadcast FP32 bias tiles (used only if BIAS_IS_1ROW)
    constexpr uint32_t cb_residual = 10;            // FP32 residual tiles (optional)
    constexpr uint32_t cb_a_slices_local = 11;      // Partial bfp8_b A slices produced locally when USE_KSPLIT == 1
    constexpr uint32_t cb_quantized_slice_tmp = 12; // 4-tile bfp8_b bounce buffer used to subtract slice k from residual
    constexpr uint32_t cb_output = 16;              // FP32 output tiles written back to DRAM by the writer kernel

#if USE_KSPLIT
    // In KSPLIT mode each core writes its local K-segment slices to `cb_a_slices_local`;
    // the writer/reader kernels then all-gather the full row of slices into `cb_a_slices_all`.
    constexpr uint32_t cb_a_slice_out = cb_a_slices_local;
#else
    // Without KSPLIT this core slices the full K row directly into `cb_a_slices_all`.
    constexpr uint32_t cb_a_slice_out = cb_a_slices_all;
#endif

#if HAS_BIAS && BIAS_IS_1ROW
    constexpr uint32_t cb_bias = cb_bias_broadcast;
#else
    constexpr uint32_t cb_bias = cb_bias_raw;
#endif

    // Initialize Tensix compute engines (UNPACK/MATH/PACK).
    // SrcOrder::Reverse maps (cb_a_slices_all -> SrcB, cb_weight_slices -> SrcA) as expected by matmul_block_k.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a_slices_all, cb_weight_slices, cb_output);
    // Reset SFPU configuration register so custom SFPLOADMACRO templates start from a clean state.
    MATH((TTI_SFPCONFIG(0, 0xF, 1)));
#if !USE_KSPLIT
    // Double-buffered Phase-1 A-slicing semaphores:
    //   `a_slice_pipe_sem` (max = 2): MATH <-> PACK handoff across the two 4-tile DEST halves.
    //   `a_slice_unpack_sem` (max = 15, !USE_LINOVL): hardware PACK -> UNPACK L1 completion signal.
    constexpr uint32_t a_slice_pipe_sem = semaphore::UNPACK_MATH_DONE;
    MATH((t6_semaphore_init(a_slice_pipe_sem, 0, 2)));
#if !USE_LINOVL
    constexpr uint32_t a_slice_unpack_sem = semaphore::PACK_DONE;
    MATH((t6_semaphore_init(a_slice_unpack_sem, 0, 15)));
#endif
#endif

#if USE_LINOVL
    // Semaphore coordinating handoff between TRISC_MATH (matmul + bias) and TRISC_PACK (SFPU GELU + pack).
    // Value 0 = MATH owns the next DEST half; value 1 = PACK owns a completed DEST half to run GELU & pack.
    constexpr uint32_t pack_gelu_sem = semaphore::PACK_DONE;
    MATH((t6_semaphore_init(pack_gelu_sem, 0, 1)));
    PACK((ozaki_sfpu::t2_begin()));
#endif

    // Wait once for the reader kernel to finish loading all required weight slices into L1.
    // All slices stay resident in `cb_weight_slices` for every output row (never popped).
    uint32_t max_b_slice_idx = 0;
    for (uint32_t pair_idx = 0; pair_idx < num_slice_pairs; ++pair_idx) {
        if (pair_b_slice_idx[pair_idx] > max_b_slice_idx) {
            max_b_slice_idx = pair_b_slice_idx[pair_idx];
        }
    }
    const uint32_t required_weight_tiles = (max_b_slice_idx + 1) * k_tiles_total * num_col_tiles;
    cb_wait_front(cb_weight_slices, required_weight_tiles);

#if HAS_BIAS
    cb_wait_front(cb_bias_raw, num_col_tiles);
#if BIAS_IS_1ROW
    // A 1D / [1, N] bias only has valid values in row 0 of each 32x32 tile.
    // Broadcast row 0 to all 32 rows once up front into `cb_bias_broadcast` so the inner
    // row loop can add bias via a fast tile copy + SFPU binary add.
    cb_reserve_back(cb_bias_broadcast, num_col_tiles);
    pack_reconfig_data_format(cb_bias_broadcast);
    constexpr uint32_t kBiasBcastChunkCols = 4;
    for (uint32_t col_tile_start = 0; col_tile_start < num_col_tiles; col_tile_start += kBiasBcastChunkCols) {
        const uint32_t chunk_cols = (num_col_tiles - col_tile_start) < kBiasBcastChunkCols
                                        ? (num_col_tiles - col_tile_start)
                                        : kBiasBcastChunkCols;
        tile_regs_acquire();
        reconfig_data_format_srca(cb_bias_raw);
        unary_bcast_init<BroadcastType::ROW>(cb_bias_raw);
        for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
            unary_bcast<BroadcastType::ROW>(cb_bias_raw, col_tile_start + col_offset, col_offset);
        }
        unary_bcast_uninit<BroadcastType::ROW>(cb_bias_raw);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
            pack_tile<true>(col_offset, cb_bias_broadcast, col_tile_start + col_offset);
        }
        tile_regs_release();
    }
    cb_push_back(cb_bias_broadcast, num_col_tiles);
    cb_pop_front(cb_bias_raw, num_col_tiles);
    cb_wait_front(cb_bias_broadcast, num_col_tiles);
#endif
#endif

    // Process up to `m_block_tiles` M-dimension tile rows per iteration.
    // All CB slot strides are fixed to `m_block_tiles` so ring-buffer pointers stay aligned on tail iterations.
    constexpr uint32_t kSliceStrideLocal = m_block_tiles * k_tiles_to_slice;
    constexpr uint32_t kSliceStrideTotal = m_block_tiles * k_tiles_total;
    constexpr uint32_t kOutputBlockTiles = m_block_tiles * max_col_tiles;

    for (uint32_t row_tile_idx = 0; row_tile_idx < num_row_tiles; row_tile_idx += m_block_tiles) {
        const uint32_t cur_m =
            (num_row_tiles - row_tile_idx < m_block_tiles) ? (num_row_tiles - row_tile_idx) : m_block_tiles;
        const uint32_t total_input_tiles = cur_m * k_tiles_to_slice;

        // =========================================================================
        // Phase 1: Split FP32 input tiles of A into `num_slices_a` bfp8_b slices
        // =========================================================================
        cb_wait_front(cb_input_a, kSliceStrideLocal);
        cb_reserve_back(cb_a_slice_out, num_slices_a * kSliceStrideLocal);
        pack_reconfig_data_format(cb_a_slice_out);
#if USE_KSPLIT
        // Double-buffered `cb_a_slices_local` may have rd_ptr != wr_ptr, so bounce through `cb_quantized_slice_tmp`.
        // Process 4 input tiles at a time: DEST[0..3] = running FP32 residuals, DEST[4..7] = prev bfp8_b slice.
        constexpr uint32_t kTilesPerDestGroup = 4;
        for (uint32_t flat_start = 0; flat_start < total_input_tiles; flat_start += kTilesPerDestGroup) {
            const uint32_t group_size = (total_input_tiles - flat_start) < kTilesPerDestGroup
                                            ? (total_input_tiles - flat_start)
                                            : kTilesPerDestGroup;
            for (uint32_t slice_idx = 0; slice_idx < num_slices_a; ++slice_idx) {
                if (slice_idx > 0) {
                    cb_wait_front(cb_quantized_slice_tmp, kTilesPerDestGroup);
                }
                tile_regs_acquire();
                if (slice_idx == 0) {
                    reconfig_data_format_srca(cb_input_a);
                    copy_init(cb_input_a);
                    for (uint32_t tile_offset = 0; tile_offset < group_size; ++tile_offset) {
                        copy_tile(cb_input_a, flat_start + tile_offset, tile_offset);
                    }
                } else {
                    if (slice_idx == 1) {
                        reconfig_data_format_srca(cb_quantized_slice_tmp);
                        copy_init(cb_quantized_slice_tmp);
                    }
                    for (uint32_t tile_offset = 0; tile_offset < group_size; ++tile_offset) {
                        copy_tile(cb_quantized_slice_tmp, tile_offset, kTilesPerDestGroup + tile_offset);
                    }
                    if (flat_start == 0 && slice_idx == 1) {
                        OZ_CFG_SUB();
                        OZ_LOAD_BINOP_REPLAY(4, false);
                    }
                    for (uint32_t tile_offset = 0; tile_offset < group_size; ++tile_offset) {
                        // DEST[tile_offset] -= DEST[tile_offset + 4]
                        OZ_BINOP_D_FAST(tile_offset);
                    }
                }
                tile_regs_commit();
                if (slice_idx > 0) {
                    cb_pop_front(cb_quantized_slice_tmp, kTilesPerDestGroup);
                }
                if (slice_idx + 1 < num_slices_a) {
                    cb_reserve_back(cb_quantized_slice_tmp, kTilesPerDestGroup);
                }
                tile_regs_wait();
                const uint32_t cur_base = slice_idx * kSliceStrideLocal + flat_start;
                for (uint32_t tile_offset = 0; tile_offset < group_size; ++tile_offset) {
                    pack_tile<true>(tile_offset, cb_a_slice_out, cur_base + tile_offset);
                }
                if (slice_idx + 1 < num_slices_a) {
                    for (uint32_t tile_offset = 0; tile_offset < group_size; ++tile_offset) {
                        pack_tile<true>(tile_offset, cb_quantized_slice_tmp, tile_offset);
                    }
                    // Release DEST ownership without zeroing DEST registers (clear_dest = false)
                    // so the FP32 residuals in DEST[0..group_size-1] survive into slice_idx + 1.
                    PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
                    cb_push_back(cb_quantized_slice_tmp, kTilesPerDestGroup);
                } else {
                    // Last slice for this group: normal release clears DEST for the next group.
                    tile_regs_release();
                }
            }
        }
#else
        // Single-buffered `cb_a_slices_all` is empty (rd_ptr == wr_ptr): pack each slice ONCE directly into
        // `cb_a_slices_all`, unpack directly from `cb_a_slices_all`, and ping-pong across the two 4-tile DEST
        // halves (Half 0: DEST[0..1] resid + DEST[2..3] prev; Half 1: DEST[4..5] resid + DEST[6..7] prev) so
        // TRISC_PACK overlaps 100% with TRISC_UNPACK + TRISC_MATH.
        uint32_t flat_start = 0;
        if (total_input_tiles >= 3u) {
            tile_regs_acquire();
            for (; flat_start + 2u < total_input_tiles; flat_start += 4u) {
                const uint32_t n0 = 2u;
                const uint32_t rem = total_input_tiles - flat_start - 2u;
                const uint32_t n1 = (rem < 2u) ? rem : 2u;

                for (uint32_t slice_idx = 0; slice_idx < num_slices_a; ++slice_idx) {
                    if (slice_idx == 0) {
                        if (flat_start > 0) {
                            MATH((TTI_STALLWAIT(p_stall::STALL_MATH | p_stall::STALL_CFG, p_stall::WAIT_SFPU)));
                        }
                        reconfig_data_format_srca(cb_input_a);
                        copy_init(cb_input_a);
                    } else if (slice_idx == 1) {
                        reconfig_data_format_srca(cb_a_slice_out);
                        copy_init(cb_a_slice_out);
                    }

                    for (uint32_t half = 0; half < 2u; ++half) {
                        const uint32_t cnt = (half == 0) ? n0 : n1;
                        const uint32_t dest_base = half * 4u;
                        const uint32_t tile_base = flat_start + half * 2u;

                        if (slice_idx == 0) {
                            MATH((TTI_SEMWAIT(
                                p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                                semaphore::t6_sem(a_slice_pipe_sem),
                                p_stall::STALL_ON_MAX)));
                            for (uint32_t t = 0; t < cnt; ++t) {
                                copy_tile(cb_input_a, tile_base + t, dest_base + t);
                            }
                            MATH((t6_semaphore_post<p_stall::MATH>(a_slice_pipe_sem)));
                        } else {
#if USE_LINOVL
                            cb_wait_front(cb_quantized_slice_tmp, 1);
#else
                            UNPACK((TTI_SEMWAIT(
                                p_stall::STALL_UNPACK | p_stall::STALL_SYNC,
                                semaphore::t6_sem(a_slice_unpack_sem),
                                p_stall::STALL_ON_ZERO)));
                            UNPACK((t6_semaphore_get<p_stall::NONE>(a_slice_unpack_sem)));
#endif
                            MATH((TTI_SEMWAIT(
                                p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                                semaphore::t6_sem(a_slice_pipe_sem),
                                p_stall::STALL_ON_MAX)));
                            const uint32_t prev_base = (slice_idx - 1u) * kSliceStrideLocal + tile_base;
                            for (uint32_t t = 0; t < cnt; ++t) {
                                copy_tile(cb_a_slice_out, prev_base + t, dest_base + 2u + t);
                            }
#if USE_LINOVL
                            cb_pop_front(cb_quantized_slice_tmp, 1);
#endif
                            if (flat_start == 0 && slice_idx == 1 && half == 0) {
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
                        const uint32_t cur_base = slice_idx * kSliceStrideLocal + tile_base;
                        for (uint32_t t = 0; t < cnt; ++t) {
                            pack_tile<true>(dest_base + t, cb_a_slice_out, cur_base + t);
                        }
                        if (slice_idx + 1 < num_slices_a) {
#if USE_LINOVL
                            cb_reserve_back(cb_quantized_slice_tmp, 1);
                            cb_push_back(cb_quantized_slice_tmp, 1);
#else
                            PACK((t6_semaphore_post<p_stall::PACK>(a_slice_unpack_sem)));
#endif
                        }
                        PACK((t6_semaphore_get<p_stall::PACK>(a_slice_pipe_sem)));
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
        }
        if (flat_start < total_input_tiles) {
            // Tail of 1 or 2 tiles: single-half SyncFull fallback.
            const uint32_t group_size = total_input_tiles - flat_start;
            for (uint32_t slice_idx = 0; slice_idx < num_slices_a; ++slice_idx) {
                if (slice_idx > 0) {
                    cb_wait_front(cb_quantized_slice_tmp, 1);
                }
                tile_regs_acquire();
                if (slice_idx == 0) {
                    reconfig_data_format_srca(cb_input_a);
                    copy_init(cb_input_a);
                    for (uint32_t t = 0; t < group_size; ++t) {
                        copy_tile(cb_input_a, flat_start + t, t);
                    }
                } else {
                    if (slice_idx == 1) {
                        reconfig_data_format_srca(cb_a_slice_out);
                        copy_init(cb_a_slice_out);
                        OZ_CFG_SUB();
                        OZ_LOAD_BINOP_REPLAY(2, false);
                    }
                    const uint32_t prev_base = (slice_idx - 1u) * kSliceStrideLocal + flat_start;
                    for (uint32_t t = 0; t < group_size; ++t) {
                        copy_tile(cb_a_slice_out, prev_base + t, 2u + t);
                    }
                    for (uint32_t t = 0; t < group_size; ++t) {
                        OZ_BINOP_D_FAST(t);
                    }
                }
                tile_regs_commit();
                if (slice_idx > 0) {
                    cb_pop_front(cb_quantized_slice_tmp, 1);
                }
                if (slice_idx + 1 < num_slices_a) {
                    cb_reserve_back(cb_quantized_slice_tmp, 1);
                }
                tile_regs_wait();
                const uint32_t cur_base = slice_idx * kSliceStrideLocal + flat_start;
                for (uint32_t t = 0; t < group_size; ++t) {
                    pack_tile<true>(t, cb_a_slice_out, cur_base + t);
                }
                if (slice_idx + 1 < num_slices_a) {
                    PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
                    cb_push_back(cb_quantized_slice_tmp, 1);
                } else {
                    tile_regs_release();
                }
            }
        }
#endif
        cb_push_back(cb_a_slice_out, num_slices_a * kSliceStrideLocal);
        cb_pop_front(cb_input_a, kSliceStrideLocal);

        // =========================================================================
        // Phase 2: Accumulate slice-pair matmuls + fused epilogue (bias/GELU/resid)
        // =========================================================================
        cb_wait_front(cb_a_slices_all, num_slices_a * kSliceStrideTotal);
#if HAS_RESID
        cb_wait_front(cb_residual, kOutputBlockTiles);
#endif
        cb_reserve_back(cb_output, kOutputBlockTiles);
        pack_reconfig_data_format(cb_output);

#if USE_LINOVL
        // Pipelined matmul + GELU path (enabled when HAS_GELU && !HAS_RESID; host guarantees m_block_tiles == 1).
        constexpr uint32_t kOverlapChunkCols = LINOVL_NCH;  // <= 4 tiles per DEST half
        const uint32_t first_chunk_cols = num_col_tiles < kOverlapChunkCols ? num_col_tiles : kOverlapChunkCols;
        tile_regs_acquire();
        uint32_t chunk_idx = 0;
        reconfig_data_format<SrcOrder::Reverse>(cb_a_slices_all, cb_weight_slices);
        matmul_block_init<true>(cb_a_slices_all, cb_weight_slices, 0, first_chunk_cols, 1, k_tiles_total);

        for (uint32_t col_tile_start = 0; col_tile_start < num_col_tiles;
             col_tile_start += kOverlapChunkCols, ++chunk_idx) {
            const uint32_t chunk_cols = (num_col_tiles - col_tile_start) < kOverlapChunkCols
                                            ? (num_col_tiles - col_tile_start)
                                            : kOverlapChunkCols;
            const uint32_t dest_half = chunk_idx & 1u;        // 0 -> DEST[0..3], 1 -> DEST[4..7]
            const uint32_t accum_dest_base = 4u * dest_half;  // Active half for this chunk's matmul output

            // Accumulate all (A slice, B slice) matmul products into DEST[accum_dest_base .. +chunk_cols-1].
            for (uint32_t pair_idx = 0; pair_idx < num_slice_pairs; ++pair_idx) {
                const uint32_t a_tile_offset = pair_a_slice_idx[pair_idx] * kSliceStrideTotal;
                const uint32_t weight_tile_offset =
                    (pair_b_slice_idx[pair_idx] * k_tiles_total) * num_col_tiles + col_tile_start;
                matmul_block_k<true>(
                    cb_a_slices_all,
                    cb_weight_slices,
                    a_tile_offset,
                    weight_tile_offset,
                    accum_dest_base,
                    false,
                    chunk_cols,
                    1,
                    k_tiles_total,
                    k_tiles_total,
                    num_col_tiles);
            }

            // Wait until TRISC_PACK has finished GELU + packing the previous chunk on the opposite DEST half.
            // Only after this point is it safe to use the SFPU or touch the opposite half for bias scratch.
            MATH((TTI_SEMWAIT(
                p_stall::STALL_SYNC | p_stall::STALL_SFPU | p_stall::STALL_MATH,
                semaphore::t6_sem(pack_gelu_sem),
                p_stall::STALL_ON_MAX)));
#if HAS_BIAS
            // Load bias into the now-free opposite DEST half and add into `accum_dest_base`.
            const uint32_t scratch_dest_base = 4u - accum_dest_base;
            reconfig_data_format_srca(cb_bias);
            copy_init(cb_bias);
            for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                copy_tile(cb_bias, col_tile_start + col_offset, scratch_dest_base + col_offset);
            }
            OZ_CFG_ADD();
            if (dest_half == 0) {
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    // DEST[col_offset] += DEST[col_offset + 4]
                    OZ_BINOP_D(col_offset, 4, false);
                }
            } else {
                for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                    // DEST[col_offset + 4] += DEST[col_offset] (reversed operand direction)
                    OZ_BINOP_D(col_offset, 4, true);
                }
            }
#endif
            // Ensure SFPU bias add is complete, zero the opposite DEST half for the next chunk's
            // matmul accumulation, re-init matmul for the next chunk width, then hand off to PACK.
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
            MATH((TT_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, 1u - dest_half)));
            {
                const uint32_t remaining_cols = num_col_tiles - col_tile_start - chunk_cols;
                const uint32_t next_chunk_cols = remaining_cols == 0
                                                     ? first_chunk_cols
                                                     : (remaining_cols < kOverlapChunkCols ? remaining_cols : kOverlapChunkCols);
                reconfig_data_format<SrcOrder::Reverse>(cb_a_slices_all, cb_weight_slices);
                matmul_block_init<true>(cb_a_slices_all, cb_weight_slices, 0, next_chunk_cols, 1, k_tiles_total);
            }
            MATH((t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(pack_gelu_sem)));

            // Pack thread: wait for MATH to finish this chunk, run exact-FP32 GELU in-place on
            // DEST[accum_dest_base .. +chunk_cols-1], pack results to `cb_output`, and signal MATH.
            PACK((TTI_SEMWAIT(
                p_stall::STALL_SFPU | p_stall::STALL_SYNC, semaphore::t6_sem(pack_gelu_sem), p_stall::STALL_ON_ZERO)));
            for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                PACK((ozaki_sfpu::t2_gelu_tile(accum_dest_base + col_offset)));
            }
            PACK((TTI_STALLWAIT(p_stall::STALL_TDMA, p_stall::WAIT_SFPU)));
            for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                pack_tile<true>(accum_dest_base + col_offset, cb_output, col_tile_start + col_offset);
            }
            PACK((t6_semaphore_get<p_stall::PACK>(pack_gelu_sem)));
        }
        PACK((ozaki_sfpu::t2_end()));
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
#else
        // Standard non-overlapped Phase 2:
        // Without bias/residual we can accumulate up to 8 output tiles at once (all 8 FP32 DEST
        // registers). When bias or residual is enabled we cap at 4 output tiles (DEST[0..3]) so
        // DEST[4..7] serve as the second-operand buffer for fast SFPU tile addition.
        constexpr uint32_t kMaxChunkCols = (HAS_BIAS || HAS_RESID) ? 4u : 8u;
        for (uint32_t col_tile_start = 0; col_tile_start < num_col_tiles; col_tile_start += kMaxChunkCols) {
            const uint32_t chunk_cols = (num_col_tiles - col_tile_start) < kMaxChunkCols
                                            ? (num_col_tiles - col_tile_start)
                                            : kMaxChunkCols;
            if (chunk_cols == 1u && cur_m > 1u) {
                // Single output column: batch up to `kMaxChunkCols` M-rows into one `matmul_block_k<true>`
                // call (`ct_dim = 1, rt_dim = m_sub`) so B slices are reused across rows in DEST.
                for (uint32_t m_start = 0; m_start < cur_m; m_start += kMaxChunkCols) {
                    const uint32_t m_sub =
                        (cur_m - m_start) < kMaxChunkCols ? (cur_m - m_start) : kMaxChunkCols;
                    tile_regs_acquire();
                    reconfig_data_format<SrcOrder::Reverse>(cb_a_slices_all, cb_weight_slices);
                    matmul_block_init<true>(cb_a_slices_all, cb_weight_slices, 0, 1, m_sub, k_tiles_total);
                    for (uint32_t pair_idx = 0; pair_idx < num_slice_pairs; ++pair_idx) {
                        const uint32_t a_tile_offset =
                            pair_a_slice_idx[pair_idx] * kSliceStrideTotal + m_start * k_tiles_total;
                        const uint32_t weight_tile_offset =
                            (pair_b_slice_idx[pair_idx] * k_tiles_total) * num_col_tiles + col_tile_start;
                        matmul_block_k<true>(
                            cb_a_slices_all,
                            cb_weight_slices,
                            a_tile_offset,
                            weight_tile_offset,
                            0,
                            false,
                            1,
                            m_sub,
                            k_tiles_total,
                            k_tiles_total,
                            num_col_tiles);
                    }
#if HAS_BIAS
                    reconfig_data_format_srca(cb_bias);
                    copy_init(cb_bias);
                    for (uint32_t r = 0; r < m_sub; ++r) {
                        copy_tile(cb_bias, col_tile_start, 4 + r);
                    }
                    OZ_CFG_ADD();
                    for (uint32_t r = 0; r < m_sub; ++r) {
                        OZ_BINOP_D(r, 4, false);
                    }
#endif
#if HAS_GELU
                    for (uint32_t r = 0; r < m_sub; ++r) {
                        OZ_GELU3_TILE(r);
                    }
#endif
#if HAS_RESID
                    reconfig_data_format_srca(cb_residual);
                    copy_init(cb_residual);
                    for (uint32_t r = 0; r < m_sub; ++r) {
                        copy_tile(cb_residual, (m_start + r) * max_col_tiles + col_tile_start, 4 + r);
                    }
#if !HAS_BIAS || HAS_GELU
                    OZ_CFG_ADD();
#endif
                    for (uint32_t r = 0; r < m_sub; ++r) {
                        OZ_BINOP_D(r, 4, false);
                    }
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t r = 0; r < m_sub; ++r) {
                        pack_tile<true>(r, cb_output, (m_start + r) * max_col_tiles + col_tile_start);
                    }
                    tile_regs_release();
                }
            } else {
                // Multi-column chunk: iterate M-rows inside the column chunk. When `HAS_BIAS && !HAS_RESID &&
                // !HAS_GELU && cur_m > 1`, keep this chunk's bias tiles resident in DEST[4..7] across all
                // `cur_m` rows by clearing only DEST[0..3] (`CLR_HALF`, half 0) between rows.
                const bool cache_bias_in_dest = (HAS_BIAS && !HAS_RESID && !HAS_GELU && cur_m > 1u);
                for (uint32_t m_off = 0; m_off < cur_m; ++m_off) {
                    tile_regs_acquire();
                    reconfig_data_format<SrcOrder::Reverse>(cb_a_slices_all, cb_weight_slices);
                    matmul_block_init<true>(cb_a_slices_all, cb_weight_slices, 0, chunk_cols, 1, k_tiles_total);
                    if (cache_bias_in_dest && m_off > 0u) {
                        MATH((TT_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, 0)));
                    }
                    for (uint32_t pair_idx = 0; pair_idx < num_slice_pairs; ++pair_idx) {
                        const uint32_t a_tile_offset =
                            pair_a_slice_idx[pair_idx] * kSliceStrideTotal + m_off * k_tiles_total;
                        const uint32_t weight_tile_offset =
                            (pair_b_slice_idx[pair_idx] * k_tiles_total) * num_col_tiles + col_tile_start;
                        matmul_block_k<true>(
                            cb_a_slices_all,
                            cb_weight_slices,
                            a_tile_offset,
                            weight_tile_offset,
                            0,
                            false,
                            chunk_cols,
                            1,
                            k_tiles_total,
                            k_tiles_total,
                            num_col_tiles);
                    }
#if HAS_BIAS
                    if (!cache_bias_in_dest || m_off == 0u) {
                        reconfig_data_format_srca(cb_bias);
                        copy_init(cb_bias);
                        for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                            copy_tile(cb_bias, col_tile_start + col_offset, 4 + col_offset);
                        }
                        OZ_CFG_ADD();
                    }
                    for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                        // DEST[col_offset] += DEST[col_offset + 4]
                        OZ_BINOP_D(col_offset, 4, false);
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
                        copy_tile(cb_residual, m_off * max_col_tiles + col_tile_start + col_offset, 4 + col_offset);
                    }
#if !HAS_BIAS || HAS_GELU
                    // Re-configure SFPU ADD macro if it was not already set by bias (or was overwritten by GELU).
                    OZ_CFG_ADD();
#endif
                    for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                        // DEST[col_offset] += DEST[col_offset + 4]
                        OZ_BINOP_D(col_offset, 4, false);
                    }
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t col_offset = 0; col_offset < chunk_cols; ++col_offset) {
                        pack_tile<true>(col_offset, cb_output, m_off * max_col_tiles + col_tile_start + col_offset);
                    }
                    if (cache_bias_in_dest && (m_off + 1u < cur_m)) {
                        PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
                    } else {
                        tile_regs_release();
                    }
                }
            }
        }
#endif

        cb_push_back(cb_output, kOutputBlockTiles);
        cb_pop_front(cb_a_slices_all, num_slices_a * kSliceStrideTotal);
#if HAS_RESID
        cb_pop_front(cb_residual, kOutputBlockTiles);
#endif
    }
}
