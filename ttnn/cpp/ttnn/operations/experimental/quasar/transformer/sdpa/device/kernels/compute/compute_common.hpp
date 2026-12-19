// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Vendored copy of ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp for the
// quasar sdpa fork. Byte-identical to the main-tree header (unmodified on the port branch); vendored to
// insulate the fork from future in-place Metal 2.0 ports of the prefill sdpa op. Transitive includes
// (q_chunk_remapping.hpp, chunked_prefill_utils.hpp, ckernel_sfpu_sdpa.h) still resolve to the
// unmodified main-tree headers.

#pragma once

#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/debug/assert.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/reduce_custom.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/q_chunk_remapping.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/chunked_prefill_utils.hpp"
#include "cpp/ttnn/kernel_lib/dest_helpers.hpp"
// ckernel_sfpu_sdpa.h has no Quasar implementation (raw WH/BH SFPI microcode for the fused
// first-column softmax primitives). On Quasar, every helper below that used a fused primitive
// is routed to generic SFPU tile ops instead (see the ARCH_QUASAR branches throughout this file).
#if (defined(TRISC_MATH) || defined(TRISC_PACK)) && !defined(ARCH_QUASAR)
#include "experimental/llk_sfpu/ckernel_sfpu_sdpa.h"
#endif

#ifdef ARCH_QUASAR
// Operand of the LAST actual pack, so pack_reconfig_out() runs pack_init ONLY on a real operand change.
// Reset to the sentinel at each kernel_main entry (reset_pack_operand_tracking()). Per-TRISC global; the
// PACK thread's copy is what gates its pack_init.
inline uint32_t g_last_pack_operand = 0xFFFFFFFFu;
ALWI void reset_pack_operand_tracking() { g_last_pack_operand = 0xFFFFFFFFu; }
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// exp(x * scale) in one SFPU pass: same LUT exp as exp_tile on a 16-bit Dest, without storing x * scale to Dest
// in between.
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_sdpa_scaled_exp(std::uint32_t scale) {
    const sfpi::vFloat s = __builtin_bit_cast(float, scale);
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = sfpi::approx_exp(sfpi::vFloat(sfpi::dst_reg[0]) * s);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
ALWI void sdpa_scaled_exp_tile(uint32_t idst, uint32_t scale_fp32) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sdpa_scaled_exp, (true, 8), idst, VectorMode::RC, scale_fp32));
}
#else
ALWI void reset_pack_operand_tracking() {}
#endif

// Switch the packer output operand to `out_dfb`.
//
// Quasar packer quirk: `pack_reconfig_data_format(new)` only updates the pack DATA FORMAT, not the output
// ring/address (api/compute/reconfig_data_format.h NOTE ARCH_QUASAR; Quasar `_llk_pack_reconfig_data_
// format_` writes only THCON_PACKER<N>_REG0_IN_DATA_FORMAT). Re-pointing the pack dest requires
// `pack_init` (→ `_llk_pack_mop_config_(buf_desc)` re-latches L1_Dest_addr). Without it the packer keeps
// writing to the previous ring → the intended DFB is never written → all-zero output, no assert (this
// caused sdpa's first emulator run to return an all-zero tensor).
//
// BUT `pack_init` is a FULL re-init: it also resets the packer's per-tile dest write pointer /
// accumulation-section state. Calling it at a SAME-operand reconfig (e.g. mid-L1-accumulate on the same
// operand) clobbers the in-progress accumulation (bounded-wrong output). So `pack_init` must run ONLY on a genuine
// operand change vs the last ACTUAL pack — tracked at runtime here (handles cross-helper carry and if-constexpr
// branches without static per-site classification; runtime-tracking design from the sdpa_decode fork).
// Requirement: every pack-operand switch goes through this wrapper; matmul_blocks / pack_tile inherit
// the wrapper-set operand (they never call pack_init/pack_reconfig themselves).
//
// WH/BH do NOT need any of this (pack_reconfig alone re-targets correctly there; validated 13/13), so
// everything is ARCH_QUASAR-gated to leave the validated WH path byte-identical.
ALWI void pack_reconfig_out(uint32_t out_dfb) {
    pack_reconfig_data_format(out_dfb);  // format always re-applied; same-operand safe
#ifdef ARCH_QUASAR
    if (out_dfb != g_last_pack_operand) {
        pack_init(out_dfb);
        g_last_pack_operand = out_dfb;
    }
#endif
}

ALWI void sdpa_reduce_copy_tile_to_dst_init_short(uint32_t dfbid, uint32_t transpose = 0) {
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        transpose, true /*transpose within 16x16 face*/, dfbid)));

#ifdef ARCH_QUASAR
    // Quasar's llk_math_eltwise_unary_datacopy_init takes no PackMode param; its trailing template
    // args are bools (unpack_to_dest, is_int_fpu_en, tilize).
    MATH((llk_math_eltwise_unary_datacopy_init<
          DataCopyType::A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE,
          false /*unpack_to_dest*/,
          false /*is_int_fpu_en*/>(dfbid)));
#else
    MATH((llk_math_eltwise_unary_datacopy_init<
          DataCopyType::A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE,
          false,  // is_int_fpu_en
          PackMode::Default>(dfbid)));
#endif
}

// Pops a constant the writer pushed once and compute read by index without popping. Waiting first makes the
// pop safe on a core that never read it; dummy_unpack orders the pop after the wait on Quasar (a bare
// wait_front -> pop_front traps the unpacker).
template <typename DFB>
ALWI void release_writer_constant(DFB& dfb, uint32_t num_tiles) {
    dfb.wait_front(num_tiles);
    dummy_unpack(dfb.get_id());
    dfb.pop_front(num_tiles);
}

/**
 * in0_dfb = max(in0_dfb, in1_dfb)
 */
template <uint32_t num_tiles, typename In0DFB, typename In1DFB>
void max_block_inplace(In0DFB& dfb_in0, In1DFB& dfb_in1) {
    const uint32_t in0 = dfb_in0.get_id();
    const uint32_t in1 = dfb_in1.get_id();
    // inputs come in full, outputs go out full
    copy_init(in0);
    copy_init(in1);
    binary_max_tile_init();
    constexpr uint32_t dst_reg_0 = 0;
    constexpr uint32_t dst_reg_1 = 1;
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(num_tiles);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        copy_tile(in0, i, dst_reg_0);
        copy_tile(in1, i, dst_reg_1);
        binary_max_tile(dst_reg_0, dst_reg_1, dst_reg_0, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst_reg_0, in0);
        tile_regs_release();
    }
    dfb_in0.pop_front(num_tiles);
    dfb_in0.reserve_back(num_tiles);
    // pack-side drain: reserve_back->push_back needs a PACR between them (dummy_unpack/UNPACR
    // can't order the pack side).
    dummy_pack(in0);
    dfb_in0.push_back(num_tiles);
}

/**
 * out_dfb = eltwise_max(in0, in1)
 */
template <VectorMode vector_mode = VectorMode::RC, typename In0DFB, typename In1DFB, typename OutDFB>
void max_block(In0DFB& dfb_in0, In1DFB& dfb_in1, OutDFB& dfb_out, uint32_t num_tiles) {
    const uint32_t in0 = dfb_in0.get_id();
    const uint32_t in1 = dfb_in1.get_id();
    const uint32_t out_dfb = dfb_out.get_id();
    // inputs come in full, outputs go out full
    copy_init(in0);
    binary_max_tile_init();

    constexpr uint32_t dst_reg_0 = 0;
    constexpr uint32_t dst_reg_1 = 1;
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(num_tiles);
    dfb_out.reserve_back(num_tiles);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        copy_tile(in0, i, dst_reg_0);
        copy_tile(in1, i, dst_reg_1);
        binary_max_tile(dst_reg_0, dst_reg_1, dst_reg_0, vector_mode);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst_reg_0, out_dfb, i);
        tile_regs_release();
    }
    dfb_out.push_back(num_tiles);
}

/**
 * out_dfb = reduce[MAX,SUM](in0_dfb * scale_dfb)
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t in0_dfb,
    uint32_t scale_dfb,
    uint32_t rows,
    uint32_t cols,
    VectorMode vector_mode = VectorMode::C,
    typename In0DFB,
    typename ScaleDFB,
    typename OutDFB,
    typename PrevDFB>
void reduce_c(In0DFB& dfb_in0, ScaleDFB& dfb_scale, OutDFB& dfb_out, PrevDFB& dfb_prev, bool do_eltwise_max = false) {
    ASSERT(dfb_in0.get_id() == in0_dfb);
    ASSERT(dfb_scale.get_id() == scale_dfb);
    const uint32_t out_dfb = dfb_out.get_id();
    const uint32_t prev_dfb = dfb_prev.get_id();
    // Precondition: in0_dfb has rows*cols produced. in0_dfb has tiles in row-major order
    // Precondition: scale_dfb has 1 produced
    // Precondition: out_dfb has rows free
    // Postcondition: in0_dfb has rows*cols produced
    // Precondition: scale_dfb has 1 produced
    // Postcondition: out_dfb has rows produced
    // If do_eltwise_max == true, prev_dfb has rows produced.

    constexpr uint32_t num_tiles = rows * cols;

#if defined REDUCE_GRANULARITY
    constexpr uint32_t dst_tiles = (rows < REDUCE_GRANULARITY) ? rows : REDUCE_GRANULARITY;
    constexpr uint32_t granularity = (rows >= REDUCE_GRANULARITY) ? (rows / REDUCE_GRANULARITY) : 1;
#else
    constexpr uint32_t dst_tiles = 1;
    constexpr uint32_t granularity = rows;
#endif

    dfb_scale.wait_front(1);
    dfb_out.reserve_back(rows);

    const uint32_t num_tiles_to_wait = dst_tiles * cols;
    uint32_t in0_wait_tiles = num_tiles_to_wait;

    uint32_t row_start_idx = 0;
    for (uint32_t g = 0; g < granularity; g++) {
        dfb_in0.wait_front(in0_wait_tiles);
        tile_regs_acquire();

        if (do_eltwise_max) {
            dfb_prev.wait_front(g * dst_tiles);
            /**
             * Copy previous max values into DST register.
             * Note that this special invocation of copy_tile is necessary to produce
             * tiles in DST with transposed faces, as `reduce_block_max_row` expects.
             */
            reconfig_data_format_srca(prev_dfb);
            sdpa_reduce_copy_tile_to_dst_init_short(prev_dfb);
            for (uint32_t i = 0; i < dst_tiles; i++) {
                const uint32_t cur_max_dst_idx = i;
                copy_tile(prev_dfb, (row_start_idx + i), cur_max_dst_idx);
            }
            reconfig_data_format_srca(in0_dfb);
        }

        /**
         * For `dst_tiles` number of rows, compute the max into the even indices of the DST register.
         */
        reduce_block_max_row_init<cols>(in0_dfb, scale_dfb, out_dfb);
        for (uint32_t i = 0; i < dst_tiles; i++) {
            const uint32_t reduce_dst_idx = i;
            reduce_block_max_row<cols>(in0_dfb, scale_dfb, (row_start_idx + i) * cols, reduce_dst_idx);
        }
        reduce_block_max_row_uninit(in0_dfb);

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_out(out_dfb);
        for (uint32_t i = 0; i < dst_tiles; i++) {
            const uint32_t cur_max_dst_idx = i;
            pack_tile<true>(cur_max_dst_idx, out_dfb, (row_start_idx + i));
        }
        tile_regs_release();

        row_start_idx += dst_tiles;
        in0_wait_tiles += num_tiles_to_wait;
    }

    dfb_out.push_back(rows);
}

// Largest divisor of n that is at most cap (cap >= 1).
constexpr uint32_t largest_divisor_at_most(uint32_t n, uint32_t cap) {
    uint32_t d = cap < n ? cap : n;
    while (n % d != 0) {
        d--;
    }
    return d;
}

/**
 * out_dfb = reduce[MAX,SUM](in0_dfb * scale_dfb)
 *
 * In this version cols does not have to be a compile-time constant.
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t in0_dfb,
    uint32_t scale_dfb,
    uint32_t rows,
    VectorMode vector_mode = VectorMode::C,
    typename In0DFB,
    typename ScaleDFB,
    typename OutDFB,
    typename PrevDFB>
void reduce_c(
    In0DFB& dfb_in0,
    ScaleDFB& dfb_scale,
    OutDFB& dfb_out,
    PrevDFB& dfb_prev,
    uint32_t cols,
    bool do_eltwise_max = false) {
    ASSERT(dfb_in0.get_id() == in0_dfb);
    ASSERT(dfb_scale.get_id() == scale_dfb);
    const uint32_t out_dfb = dfb_out.get_id();
    const uint32_t prev_dfb = dfb_prev.get_id();
    // Precondition: in0_dfb has rows*cols produced. in0_dfb has tiles in row-major order
    // Precondition: scale_dfb has 1 produced
    // Precondition: out_dfb has rows free
    // Postcondition: in0_dfb has rows*cols produced
    // Precondition: scale_dfb has 1 produced
    // Postcondition: out_dfb has rows produced

    uint32_t num_tiles = rows * cols;
    dfb_scale.wait_front(1);
    dfb_in0.wait_front(num_tiles);
    dfb_out.reserve_back(rows);

    pack_reconfig_out(out_dfb);

    binary_max_tile_init();
    // Each row needs a reduce tile and a prev-max tile in DEST.
    constexpr uint32_t group = largest_divisor_at_most(rows, compute_kernel_lib::DEST_AUTO_LIMIT / 2);

    for (uint32_t g = 0; g < rows; g += group) {
        reconfig_data_format_srca(in0_dfb);
        tile_regs_acquire();
        reduce_init<pool_type, reduce_dim>(in0_dfb, scale_dfb, out_dfb);
        for (uint32_t i = 0; i < group; i++) {
            for (uint32_t j = 0; j < cols; j++) {
                reduce_tile<pool_type, reduce_dim>(in0_dfb, scale_dfb, (g + i) * cols + j, 0, i);
            }
        }
        reduce_uninit();
        if (do_eltwise_max) {
            reconfig_data_format_srca(prev_dfb);
            copy_init(prev_dfb);
            for (uint32_t i = 0; i < group; i++) {
                copy_tile(prev_dfb, g + i, group + i);
            }
            for (uint32_t i = 0; i < group; i++) {
                binary_max_tile(i, group + i, i, vector_mode);
            }
        }

        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < group; i++) {
            pack_tile(i, out_dfb);
        }
        tile_regs_release();
    }

    dfb_out.push_back(rows);
}

#if defined(TRISC_MATH) && !defined(ARCH_QUASAR)
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void recip_tile_first_column(uint32_t idst) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE, is_fp32_dest_acc_en, calculate_recip_first_column, (is_fp32_dest_acc_en), idst, VectorMode::C);
}
#endif

/**
 * in_dfb = 1 / in_dfb
 */
template <typename InDFB>
void recip_block_inplace(InDFB& dfb_in, uint32_t num_tiles) {
    const uint32_t in_dfb = dfb_in.get_id();
    // Precondition: in_dfb has num_tiles produced
    // Postcondition: in_dfb has num_tiles produced
    reconfig_data_format_srca(in_dfb);
    copy_init(in_dfb);
#ifdef ARCH_QUASAR
    recip_tile_init();
#else
    // The first-column helper uses SFPI, not full-tile LOADMACRO/replay state.
    MATH(SFPU_UNARY_INIT_FN(reciprocal, sfpu::sfpu_reciprocal_init, (APPROX)));
#endif
    pack_reconfig_out(in_dfb);

    dfb_in.wait_front(num_tiles);
#ifdef ARCH_QUASAR
    constexpr uint32_t batch = compute_kernel_lib::DEST_AUTO_LIMIT;
    for (uint32_t b = 0; b < num_tiles; b += batch) {
        const uint32_t n = (num_tiles - b < batch) ? num_tiles - b : batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(in_dfb, b + i, i);
        }
        for (uint32_t i = 0; i < n; ++i) {
            recip_tile(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, in_dfb);
        }
        tile_regs_release();
    }
#else
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        copy_tile(in_dfb, i, 0);
        MATH((recip_tile_first_column(0)));  // WH/BH fused fast path
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, in_dfb);
        tile_regs_release();
    }
#endif
    dfb_in.pop_front(num_tiles);
    dfb_in.reserve_back(num_tiles);
    // Requires Quasar pack-side drain
    dummy_pack(in_dfb);
    dfb_in.push_back(num_tiles);
}

/**
 * in0_dfb = exp((in0_dfb - in1_dfb) * scale_fp32)
 */
template <
    uint32_t in0_dfb,
    uint32_t rows,
    uint32_t scale_fp32,
    bool write_result_inplace = true,
    bool do_reduce = true,
    VectorMode vector_mode = VectorMode::RC,
    typename In0DFB,
    typename In1DFB,
    typename ReduceDFB>
void sub_exp_block_bcast_cols_inplace(
    In0DFB& dfb_in0, In1DFB& dfb_in1, ReduceDFB& dfb_reduce, uint32_t cols, bool reduce_accumulate = false) {
    ASSERT(dfb_in0.get_id() == in0_dfb);
    const uint32_t in1_dfb = dfb_in1.get_id();
    const uint32_t reduce_dfb = dfb_reduce.get_id();
    // Precondition: in0_dfb has rows*cols produced
    // Precondition: in1_dfb has rows produced
    // Postcondition: in0_dfb has rows*cols produced
    // Postcondition: in1_dfb has rows produced
    // llk_unpack_AB_init (inside sub_bcast_cols_init) validates the live
    // unpacker configuration.  Reconfigure first: qk_im can be FP32 while the
    // row maximum is BF16, notably after applying a windowed BF16 mask.
    reconfig_data_format(in0_dfb, in1_dfb);
    sub_bcast_cols_init(in0_dfb, in1_dfb);

#ifndef ARCH_QUASAR
    // The exponential function uses InputClamping::None for better performance. This version
    // produces incorrect outputs for inputs <~ -88, but those outputs are guaranteed to be negative.
    // Enable packer ReLU to zero any negative values produced by the exponential approximation.
    exp_tile_init<true /* approx */, scale_fp32, InputClamping::None>();
#endif
    // Quasar applies scale_fp32 inside sdpa_scaled_exp_tile; the ReLU config below stays shared for both archs.
    PACK((llk_pack_relu_config(ReluConfig::zero())));

    dfb_in0.wait_front(rows * cols);
    dfb_in1.wait_front(rows);
    if constexpr (do_reduce) {
        dfb_reduce.reserve_back(rows);
    }

#ifdef SUB_EXP_GRANULARITY
    uint32_t dst_tiles = (cols < SUB_EXP_GRANULARITY) ? cols : SUB_EXP_GRANULARITY;
    uint32_t granularity = (cols >= SUB_EXP_GRANULARITY) ? (cols / SUB_EXP_GRANULARITY) : 1;
#else
    uint32_t dst_tiles = cols;
    uint32_t granularity = 1;
#endif

#ifdef ARCH_QUASAR
    if (granularity == 1 && 2 * dst_tiles <= compute_kernel_lib::DEST_AUTO_LIMIT && rows % 2 == 0) {
        const uint32_t n = 2 * dst_tiles;
        for (uint32_t i = 0; i < rows; i += 2) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                sub_tiles_bcast_cols(in0_dfb, in1_dfb, j, i, j);
            }
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                sub_tiles_bcast_cols(in0_dfb, in1_dfb, dst_tiles + j, i + 1, dst_tiles + j);
            }
            exp_tile_init<true /* approx */>();
            for (uint32_t j = 0; j < n; ++j) {
                sdpa_scaled_exp_tile(j, scale_fp32);
            }
            tile_regs_commit();
            if constexpr (write_result_inplace) {
                dfb_in0.pop_front(n);
                dfb_in0.reserve_back(n);
            }
            tile_regs_wait();
            if constexpr (write_result_inplace) {
                pack_reconfig_out(in0_dfb);
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(j, in0_dfb);
                }
                dfb_in0.push_back(n);
            }
            if constexpr (do_reduce) {
                pack_reconfig_out(reduce_dfb);
                for (uint32_t r = 0; r < 2; ++r) {
                    if (reduce_accumulate) {
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                    for (uint32_t j = 0; j < dst_tiles; ++j) {
                        pack_tile<true>(r * dst_tiles + j, reduce_dfb, i + r);
                        if (j == 0) {
                            PACK((llk_pack_reconfig_l1_acc(1)));
                        }
                    }
                    PACK((llk_pack_reconfig_l1_acc(0)));
                }
            }
            tile_regs_release();
        }
        if constexpr (do_reduce) {
            dfb_reduce.push_back(rows);
        }
        PACK((llk_pack_relu_config(ReluConfig::none())));
        return;
    }
#endif
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t u = 0; u < granularity; u++) {
            tile_regs_acquire();
#ifdef ARCH_QUASAR
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                sub_tiles_bcast_cols(in0_dfb, in1_dfb, j, i, j);
            }
            exp_tile_init<true /* approx */>();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                sdpa_scaled_exp_tile(j, scale_fp32);
            }
#else
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                sub_tiles_bcast_cols(in0_dfb, in1_dfb, j, i, j);
                constexpr int iterations = (vector_mode == VectorMode::RC) ? 32 /*ITER*/ : 8 /*ITER*/;
                constexpr VectorMode vector_mode_exp = (vector_mode == VectorMode::RC) ? VectorMode::None : vector_mode;
                exp_tile<true /* approx */, false /* scale_en */, InputClamping::None, iterations>(j, vector_mode_exp);
            }
#endif
            tile_regs_commit();

            if constexpr (write_result_inplace) {
                dfb_in0.pop_front(dst_tiles);
                dfb_in0.reserve_back(dst_tiles);
            }

            tile_regs_wait();

            if constexpr (write_result_inplace) {
                pack_reconfig_out(in0_dfb);
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    pack_tile(j, in0_dfb);
                }
                // Granular write output to enable following matmul unpack to start early.
                dfb_in0.push_back(dst_tiles);
            }

            if constexpr (do_reduce) {
                pack_reconfig_out(reduce_dfb);
                // While we have results in DST, take advantage of L1 accumulation
                // to reduce row x cols tiles to rows x 1 tiles.
                if (u > 0 || reduce_accumulate) {
                    // If on the same row, keep accumulating
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    pack_tile<true>(j, reduce_dfb, i);
                    if (u == 0 && j == 0) {
                        // If this was the first tile of a row, start accumulating
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                }
            }
            tile_regs_release();
            if constexpr (do_reduce) {
                PACK((llk_pack_reconfig_l1_acc(0)));
            }
        }
    }
    if constexpr (do_reduce) {
        dfb_reduce.push_back(rows);
    }

    PACK((llk_pack_relu_config(ReluConfig::none())));
}

/**
 * out_dfb = in0_dfb * in1_dfb
 * @tparam rows - Number of rows of tiles
 * @tparam cols - Number of columns of tiles
 * @tparam immediate_pop - If true, uses tile-by-tile processing with immediate DFB pop after each tile.
 *                         If false, uses batched processing with deferred DFB pop, processing multiple tiles in
 * parallel.
 * @tparam pack_accumulate - If true, enables L1 accumulation to accumulate results onto existing tiles
 *                           in out_dfb. Only supported when immediate_pop=false.
 */
template <
    uint32_t rows,
    uint32_t cols,
    bool immediate_pop,
    bool pack_accumulate,
    typename In0DFB,
    typename In1DFB,
    typename OutDFB>
void mul_block_bcast_cols(In0DFB& dfb_in0, In1DFB& dfb_in1, OutDFB& dfb_out) {
    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    const uint32_t out_dfb = dfb_out.get_id();
    // Precondition: in0_dfb has rows*cols produced
    // Precondition: in1_dfb has rows produced
    // Precondition: out_dfb has rows*cols produced
    // Postcondition: in0_dfb empty
    // Postcondition: in1_dfb empty
    // Postcondition: out_dfb has rows*cols produced

    constexpr uint32_t num_tiles = rows * cols;

    reconfig_data_format(in0_dfb, in1_dfb);
    pack_reconfig_out(out_dfb);
    mul_bcast_cols_init(in0_dfb, in1_dfb);
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(rows);

    if constexpr (immediate_pop) {
        static_assert(!pack_accumulate, "Unsupported parameter configuration");
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t j = 0; j < cols; ++j) {
                tile_regs_acquire();
                mul_tiles_bcast_cols(in0_dfb, in1_dfb, 0, i, 0);
                tile_regs_commit();
                dfb_in0.pop_front(1);
                dfb_out.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, out_dfb);
                tile_regs_release();
                dfb_out.push_back(1);
            }
        }
        dfb_in1.pop_front(rows);
    } else {
#ifdef DHT_GRANULARITY
        constexpr uint32_t dst_tiles = (cols < DHT_GRANULARITY) ? cols : DHT_GRANULARITY;
        constexpr uint32_t granularity = (cols >= DHT_GRANULARITY) ? (cols / DHT_GRANULARITY) : 1;
#else
        constexpr uint32_t dst_tiles = 1;
        constexpr uint32_t granularity = cols;
#endif
        PACK((llk_pack_reconfig_l1_acc(pack_accumulate)));
        if (!pack_accumulate) {
            dfb_out.reserve_back(num_tiles);
        }
        uint32_t in0_index = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t u = 0; u < granularity; ++u) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    mul_tiles_bcast_cols(in0_dfb, in1_dfb, in0_index, i, j);
                    in0_index++;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    pack_tile(j, out_dfb);
                }
                tile_regs_release();
            }
        }
        dfb_in1.pop_front(rows);
        dfb_in0.pop_front(num_tiles);
        if (pack_accumulate) {
            PACK((llk_pack_reconfig_l1_acc(false)));
            dfb_out.pop_front(num_tiles);
            dfb_out.reserve_back(num_tiles);
            // Requires Quasar pack-side drain
            dummy_pack(out_dfb);
            dfb_out.push_back(num_tiles);
        } else {
            dfb_out.push_back(num_tiles);
        }
    }
}

/**
 * in0_dfb *= in1_dfb
 */
template <uint32_t rows, uint32_t cols, typename In0DFB, typename In1DFB>
void mul_block_bcast_cols_inplace(In0DFB& dfb_in0, In1DFB& dfb_in1) {
    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    // Precondition: in0_dfb has rows*cols produced
    // Precondition: in1_dfb has rows produced
    // Postcondition: in0_dfb has rows*cols produced
    // Postcondition: in1_dfb has rows consumed

    constexpr uint32_t num_tiles = rows * cols;

#ifdef DHT_GRANULARITY
    constexpr uint32_t dst_tiles = (cols < DHT_GRANULARITY) ? cols : DHT_GRANULARITY;
    constexpr uint32_t granularity = (cols >= DHT_GRANULARITY) ? (cols / DHT_GRANULARITY) : 1;
#else
    constexpr uint32_t dst_tiles = 1;
    constexpr uint32_t granularity = cols;
#endif

    reconfig_data_format(in0_dfb, in1_dfb);
    mul_bcast_cols_init(in0_dfb, in1_dfb);
    pack_reconfig_out(in0_dfb);
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(rows);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t u = 0; u < granularity; ++u) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                mul_tiles_bcast_cols(in0_dfb, in1_dfb, j, i, j);
            }
            tile_regs_commit();
            dfb_in0.pop_front(dst_tiles);
            dfb_in0.reserve_back(dst_tiles);
            tile_regs_wait();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                pack_tile(j, in0_dfb);
            }
            dfb_in0.push_back(dst_tiles);
            tile_regs_release();
        }
    }
    dfb_in1.pop_front(rows);
    reconfig_data_format_srcb(in0_dfb);
}

template <uint32_t in1_scalar_dfb, uint32_t num_tiles, typename In0DFB, typename In1ScalarDFB>
void mul_block_bcast_scalar_inplace(In0DFB& dfb_in0, In1ScalarDFB& dfb_in1_scalar) {
    ASSERT(dfb_in1_scalar.get_id() == in1_scalar_dfb);
    const uint32_t in0_dfb = dfb_in0.get_id();
    // Precondition: in0_dfb has num_tiles produced
    // Precondition: in1_scalar_dfb has 1 produced
    // Postcondition: in0_dfb has num_tiles produced
    // Postcondition: in1_scalar_dfb has 1 produced

#ifdef STATS_GRANULARITY
    constexpr uint32_t dst_tiles = STATS_GRANULARITY;
    constexpr uint32_t granularity = num_tiles / STATS_GRANULARITY;
#else
    constexpr uint32_t dst_tiles = 1;
    constexpr uint32_t granularity = num_tiles;
#endif

    reconfig_data_format(in0_dfb, in1_scalar_dfb);
    mul_bcast_scalar_init(in0_dfb, in1_scalar_dfb);
    dfb_in0.wait_front(num_tiles);
    dfb_in1_scalar.wait_front(1);
    uint32_t in0_index = 0;
    for (uint32_t g = 0; g < granularity; ++g) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < dst_tiles; ++i) {
            mul_tiles_bcast_scalar(in0_dfb, in1_scalar_dfb, in0_index, 0, i);
            in0_index++;
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < dst_tiles; ++i) {
            pack_tile(i, in0_dfb);
        }
        tile_regs_release();
    }
    dfb_in0.pop_front(num_tiles);
    dfb_in0.reserve_back(num_tiles);
    // Requires Quasar pack-side drain
    dummy_pack(in0_dfb);
    dfb_in0.push_back(num_tiles);
}

/**
 * in0_dfb += in1_dfb
 */
template <bool pop_in1 = true, typename In0DFB, typename In1DFB>
void add_block_inplace(In0DFB& dfb_in0, In1DFB& dfb_in1, uint32_t num_tiles) {
    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    // Precondition: in0_dfb and in1_dfb have num_tiles produced
    // Postcondition: in0_dfb has num_tiles produced
    // Postcondition: in1_dfb has num_tiles consumed

    reconfig_data_format(in0_dfb, in1_dfb);
    pack_reconfig_out(in0_dfb);
    add_init(in0_dfb, in1_dfb);
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(num_tiles);
    constexpr uint32_t batch = compute_kernel_lib::DEST_AUTO_LIMIT;
    for (uint32_t b = 0; b < num_tiles; b += batch) {
        const uint32_t n = (num_tiles - b < batch) ? num_tiles - b : batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; i++) {
            add_tiles(in0_dfb, in1_dfb, b + i, b + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile(i, in0_dfb);
        }
        tile_regs_release();
    }

    dfb_in0.pop_front(num_tiles);
    if (pop_in1) {
        dfb_in1.pop_front(num_tiles);
    }
    dfb_in0.reserve_back(num_tiles);
    // Requires Quasar pack-side drain
    dummy_pack(in0_dfb);
    dfb_in0.push_back(num_tiles);
}

template <typename In0DFB, typename In1DFB>
void mul_tiles_bcast_cols_inplace(In0DFB& dfb_in0, In1DFB& dfb_in1, uint32_t num_tiles) {
    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    /**
     * Given in0_dfb and in1_dfb, multiply each tile of in0_dfb by the corresponding tile of in1_dfb
     * and bcast cols of in1_dfb.
     */
    // Precondition: in0_dfb and in1_dfb have num_tiles produced
    // Postcondition: in0_dfb has num_tiles produced
    // Postcondition: in1_dfb has num_tiles produced

    reconfig_data_format(in0_dfb, in1_dfb);
    mul_bcast_cols_init(in0_dfb, in1_dfb);
    pack_reconfig_out(in0_dfb);
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(in0_dfb, in1_dfb, 0, i, 0);
        tile_regs_commit();
        dfb_in0.pop_front(1);
        dfb_in0.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, in0_dfb);
        tile_regs_release();
        dfb_in0.push_back(1);
    }
}

/**
 * in0_dfb *= in1_dfb
 */
template <typename In0DFB, typename In1DFB>
void mul_block_inplace(In0DFB& dfb_in0, In1DFB& dfb_in1, uint32_t num_tiles) {
    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    // Precondition: in0_dfb and in1_dfb have num_tiles produced
    // Postcondition: in0_dfb has num_tiles produced
    // Postcondition: in1_dfb has num_tiles produced

    mul_init(in0_dfb, in1_dfb);
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        invalidate_l1_cache();
        tile_regs_acquire();
        mul_tiles(in0_dfb, in1_dfb, 0, i, 0);
        tile_regs_commit();
        dfb_in0.pop_front(1);
        dfb_in0.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, in0_dfb);
        tile_regs_release();
        dfb_in0.push_back(1);
    }
}

#if (defined(TRISC_MATH) || defined(TRISC_PACK)) && !defined(ARCH_QUASAR)

template <bool SDPA_EXP_APPROX_MODE, uint16_t scale_bf16, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void exp_tile_first_column(uint32_t idst) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential_first_column,
        (SDPA_EXP_APPROX_MODE, scale_bf16, is_fp32_dest_acc_en),
        idst,
        VectorMode::C);
}
#endif  // (defined(TRISC_MATH) || defined(TRISC_PACK)) && !defined(ARCH_QUASAR)

/**
 * out_dfb = exp((in0_dfb - in1_dfb) * scale_fp32)
 */
template <uint32_t scale_fp32, typename In0DFB, typename In1DFB, typename OutDFB>
void sub_exp_block(In0DFB& dfb_in0, In1DFB& dfb_in1, OutDFB& dfb_out, uint32_t num_tiles) {
    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    const uint32_t out_dfb = dfb_out.get_id();
    // Precondition: in0_dfb and in1_dfb have num_tiles produced
    // Postcondition: out_dfb has num_tiles produced
    // Postcondition: in0_dfb and in1_dfb has num_tiles produced

    sub_init(in0_dfb, in1_dfb);
#ifndef ARCH_QUASAR
    exp_tile_init<EXP_APPROX_MODE>();
#endif
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(num_tiles);
    dfb_out.reserve_back(num_tiles);

#ifndef ARCH_QUASAR
    // Convert scale_fp32 to bf16 scale
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;
#endif

#ifdef ARCH_QUASAR
    constexpr uint32_t batch = compute_kernel_lib::DEST_AUTO_LIMIT;
    for (uint32_t b = 0; b < num_tiles; b += batch) {
        const uint32_t n = (num_tiles - b < batch) ? num_tiles - b : batch;
        invalidate_l1_cache();
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; i++) {
            sub_tiles(in0_dfb, in1_dfb, b + i, b + i, i);
        }
        exp_tile_init<true>();
        for (uint32_t i = 0; i < n; i++) {
            sdpa_scaled_exp_tile(i, scale_fp32);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile(i, out_dfb);
        }
        tile_regs_release();
        dfb_out.push_back(n);
    }
#else
    for (uint32_t i = 0; i < num_tiles; i++) {
        invalidate_l1_cache();
        tile_regs_acquire();
        sub_tiles(in0_dfb, in1_dfb, i, i, 0);
        MATH((exp_tile_first_column<EXP_APPROX_MODE, scale_bf16>(0)));  // WH/BH fused fast path
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_dfb);
        tile_regs_release();
        dfb_out.push_back(1);
    }
#endif
}

#if defined(TRISC_MATH) && !defined(ARCH_QUASAR)
template <VectorMode vector_mode = VectorMode::C, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void fused_max_sub_exp_add_tile(uint32_t idst, int scale_bf16) {
    constexpr bool reuse_cur_max_tile = is_fp32_dest_acc_en && DST_SYNC_MODE == DstSync::SyncHalf;
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_fused_max_sub_exp_add_tile,
        (is_fp32_dest_acc_en, reuse_cur_max_tile),
        idst,
        vector_mode,
        scale_bf16);
}
#endif

template <
    uint32_t scale_fp32,
    VectorMode vector_mode = VectorMode::C,
    typename WorkerMaxDFB,
    typename WorkerSumDFB,
    typename CurMaxDFB,
    typename PrevMaxDFB,
    typename CurSumDFB,
    typename PrevSumDFB,
    typename ExpMaxDiffDFB,
    typename ExpMaxDiff2DFB>
void correction_block(
    WorkerMaxDFB& dfb_worker_max_obj,
    WorkerSumDFB& dfb_worker_sum_obj,
    CurMaxDFB& dfb_cur_max_obj,
    PrevMaxDFB& dfb_prev_max_obj,
    CurSumDFB& dfb_cur_sum_obj,
    PrevSumDFB& dfb_prev_sum_obj,
    ExpMaxDiffDFB& dfb_exp_max_diff_obj,
    ExpMaxDiff2DFB& dfb_exp_max_diff_2_obj,
    uint32_t num_head_tiles) {
    const uint32_t dfb_worker_max = dfb_worker_max_obj.get_id();
    const uint32_t dfb_worker_sum = dfb_worker_sum_obj.get_id();
    const uint32_t dfb_cur_max = dfb_cur_max_obj.get_id();
    const uint32_t dfb_prev_max = dfb_prev_max_obj.get_id();
    const uint32_t dfb_cur_sum = dfb_cur_sum_obj.get_id();
    const uint32_t dfb_prev_sum = dfb_prev_sum_obj.get_id();
    const uint32_t dfb_exp_max_diff = dfb_exp_max_diff_obj.get_id();
    const uint32_t dfb_exp_max_diff_2 = dfb_exp_max_diff_2_obj.get_id();
    dfb_worker_max_obj.wait_front(num_head_tiles);
    dfb_worker_sum_obj.wait_front(num_head_tiles);
    dfb_prev_max_obj.wait_front(num_head_tiles);
    dfb_prev_sum_obj.wait_front(num_head_tiles);

    dfb_cur_max_obj.reserve_back(num_head_tiles);
    dfb_cur_sum_obj.reserve_back(num_head_tiles);
    dfb_exp_max_diff_obj.reserve_back(num_head_tiles);
    dfb_exp_max_diff_2_obj.reserve_back(num_head_tiles);

    constexpr uint32_t dst_reg_0 = 0;  // dst_reg_0 is used for prev_max
    constexpr uint32_t dst_reg_1 = 1;  // dst_reg_1 is used for worker_max
    constexpr uint32_t dst_reg_2 = 2;  // cur_max output; also worker_sum input in FP32 half-sync
    constexpr uint32_t dst_reg_3 = 3;  // dst_reg_3 is used for prev_sum, returns cur_sum
    constexpr uint32_t dst_reg_4 = 4;  // worker_sum in the five-tile layout
    // #56171: FP32 half-sync only has slots 0..3. Reuse the cur_max output
    // slot for worker_sum, which the SFPU loads before writing cur_max.
    constexpr uint32_t worker_sum_dst = (DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf) ? dst_reg_2 : dst_reg_4;
    static_assert(
        worker_sum_dst < compute_kernel_lib::DEST_AUTO_LIMIT,
        "correction_block DST layout exceeds DEST capacity for this sync/accum mode");

#ifndef ARCH_QUASAR
    // convert scale from fp32 to bf16
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;
#endif

    for (uint32_t i = 0; i < num_head_tiles; i++) {
        tile_regs_acquire();
        copy_init(dfb_worker_max);
#ifndef ARCH_QUASAR
        exp_tile_init<EXP_APPROX_MODE>();
#endif
        copy_tile(dfb_prev_max, i, dst_reg_0);
        copy_tile(dfb_worker_max, i, dst_reg_1);
        copy_tile(dfb_prev_sum, i, dst_reg_3);
        copy_tile(dfb_worker_sum, i, worker_sum_dst);
#ifdef ARCH_QUASAR
        // No fused max/sub/exp/add primitive on Quasar. Decompose into generic dst-to-dst SFPU
        // ops: cur_max = max(prev_max, worker_max); exp_prev/exp_worker = exp((prev/worker_max -
        // cur_max) * scale); cur_sum = exp_prev*prev_sum + exp_worker*worker_sum. Full-tile ops
        // are numerically safe here; only column 0 is consumed downstream. Each op family's _init
        // reprograms shared SFPU state (e.g. LREG polynomial constants), so it must be re-issued
        // immediately before that family's calculate call, not hoisted above the other families.
        binary_max_tile_init();
        binary_max_tile(dst_reg_0, dst_reg_1, dst_reg_2);  // cur_max = max(prev_max, worker_max)
        sub_binary_tile_init();
        sub_binary_tile(dst_reg_0, dst_reg_2, dst_reg_0);  // dst_reg_0 = prev_max - cur_max
        sub_binary_tile(dst_reg_1, dst_reg_2, dst_reg_1);  // dst_reg_1 = worker_max - cur_max
        // Quasar's exp only supports scale=1.0 (see exp_init's static_assert), so scale_fp32
        // (already fp32-encoded) is applied via a separate multiply before an unscaled exp.
        binop_with_scalar_tile_init();
        mul_unary_tile(dst_reg_0, scale_fp32);  // dst_reg_0 = (prev_max - cur_max) * scale
        mul_unary_tile(dst_reg_1, scale_fp32);  // dst_reg_1 = (worker_max - cur_max) * scale
        exp_tile_init<EXP_APPROX_MODE>();
        exp_tile<EXP_APPROX_MODE, false /*scale_en*/>(dst_reg_0);  // dst_reg_0 = exp_prev
        exp_tile<EXP_APPROX_MODE, false /*scale_en*/>(dst_reg_1);  // dst_reg_1 = exp_worker
        mul_binary_tile_init();
        mul_binary_tile(dst_reg_1, worker_sum_dst, worker_sum_dst);  // exp_worker * worker_sum
        mul_binary_tile(dst_reg_0, dst_reg_3, dst_reg_3);            // exp_prev * prev_sum
        add_binary_tile_init();
        add_binary_tile(dst_reg_3, worker_sum_dst, dst_reg_3);  // cur_sum
#else
        MATH((fused_max_sub_exp_add_tile<vector_mode>(0, scale_bf16)));  // WH/BH fused fast path
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst_reg_0, dfb_exp_max_diff);
        pack_tile(dst_reg_1, dfb_exp_max_diff_2);
        pack_tile(dst_reg_2, dfb_cur_max);
        pack_tile(dst_reg_3, dfb_cur_sum);
        tile_regs_release();
        dfb_cur_max_obj.push_back(1);
        dfb_cur_sum_obj.push_back(1);
        dfb_exp_max_diff_obj.push_back(1);
        dfb_exp_max_diff_2_obj.push_back(1);
    }
    dfb_prev_sum_obj.pop_front(num_head_tiles);
    dfb_worker_sum_obj.pop_front(num_head_tiles);
}

// Writes sum * bcast_cols(emd) into num_tiles reserved behind the running sum, unpushed: the caller L1-accumulates
// the new partial sums onto it, pushes it and pops the old sum. emd is not popped.
template <typename DSumDFB, typename DEmdDFB>
void rescale_sum_into_reserved(DSumDFB& d_sum, DEmdDFB& d_emd, uint32_t num_tiles) {
    const uint32_t dfb_sum = d_sum.get_id();
    const uint32_t dfb_emd = d_emd.get_id();
    d_sum.wait_front(num_tiles);
    d_emd.wait_front(num_tiles);
    d_sum.reserve_back(num_tiles);
    reconfig_data_format(dfb_sum, dfb_emd);
    pack_reconfig_out(dfb_sum);
    mul_bcast_cols_init(dfb_sum, dfb_emd);
    constexpr uint32_t batch = compute_kernel_lib::DEST_AUTO_LIMIT;
    for (uint32_t b = 0; b < num_tiles; b += batch) {
        const uint32_t n = (num_tiles - b < batch) ? num_tiles - b : batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; i++) {
            mul_tiles_bcast_cols(dfb_sum, dfb_emd, b + i, b + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile<true>(i, dfb_sum, b + i);
        }
        tile_regs_release();
    }
}

template <typename InDFB, typename OutDFB>
void copy_block(InDFB& dfb_in, OutDFB& dfb_out, uint32_t num_tiles) {
    const uint32_t in_dfb = dfb_in.get_id();
    const uint32_t out_dfb = dfb_out.get_id();
    // Precondition: in_dfb has num_tiles produced
    // Precondition: out_dfb has num_tiles free
    // Postcondition: in_dfb has num_tiles consumed
    // Postcondition: out_dfb has num_tiles produced
    copy_init(in_dfb);
    dfb_in.wait_front(num_tiles);
    dfb_out.reserve_back(num_tiles);
#pragma GCC unroll 0
    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        copy_tile(in_dfb, i, 0 /*dst*/);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_dfb);
        tile_regs_release();
        dfb_out.push_back(1);
    }
    dfb_in.pop_front(num_tiles);
}

template <typename InDFB, typename OutDFB>
void log_block(InDFB& dfb_in, OutDFB& dfb_out, uint32_t num_tiles) {
    const uint32_t in_dfb = dfb_in.get_id();
    const uint32_t out_dfb = dfb_out.get_id();
    reconfig_data_format_srca(in_dfb);
    pack_reconfig_out(out_dfb);
    copy_init(in_dfb);
    // log_tile SFPU is not wired up on Quasar; log_block is only used on the (untested) attention-sink
    // path, so guard the log ops out there. On Quasar this degrades log_block to a plain copy — revisit
    // when attention-sink is brought up on Quasar.
#ifndef ARCH_QUASAR
    MATH((log_tile_init()));
#endif
    dfb_in.wait_front(num_tiles);
    dfb_out.reserve_back(num_tiles);

    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        copy_tile(in_dfb, i, 0 /*dst*/);
#ifndef ARCH_QUASAR
        MATH((log_tile(0)));
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_dfb);
        tile_regs_release();
        dfb_out.push_back(1);
    }
}

template <typename In0DFB, typename In1DFB, typename OutDFB>
void sigmoid_sub(In0DFB& dfb_in0, In1DFB& dfb_in1, OutDFB& dfb_out, uint32_t num_tiles) {
    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    const uint32_t out_dfb = dfb_out.get_id();
    // out_dfb = sigmoid(in0_dfb - in1_dfb)
    /**
     * sigmoid(x) is accurately implemented as 1 / (1 + exp(-x))
     * This function manually implements the composite, accurate sigmoid.
     *
     * Each input tile has only the first column containing valid data, so VectorMode::C is a useful optimization.
     */
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(num_tiles);
    dfb_out.reserve_back(num_tiles);
    sub_init(in0_dfb, in1_dfb);
#ifdef ARCH_QUASAR
    // Quasar ships a generic accurate sigmoid SFPU op, so there's no need for the manual
    // exp(-x)/add-1/reciprocal decomposition the WH/BH fused fast path uses below.
    sigmoid_tile_init();
#else
    exp_tile_init<false>();
    // recip_tile_first_column() calls the scalar sfpu_reciprocal_iter path, so initialize exactly
    // that SFPU state here. Blackhole needs vConstFloatPrgm0 = 2.0 for Newton-Raphson; Wormhole
    // needs vConstFloatPrgm0/1/2 loaded with reciprocal polynomial coefficients.
    // This init programs persistent SFPU constants, not per-tile data. It intentionally comes after
    // exp_tile_init<false>() because the exp call below is the custom exp_tile_first_column<false>(),
    // whose polynomial implementation loads the constants it consumes into LREGs in the tile body; it
    // does not depend on vConstFloatPrgm* state from exp_tile_init. Conversely, that exp body also
    // does not clobber the reciprocal constants, so one reciprocal init before the tile loop is enough.
    // That holds for exp_tile_first_column only. The regular exp_tile (the commented-out call in the
    // loop) takes its constants from the programmable registers exp_tile_init sets (vConstFloatPrgm0..1
    // on a bf16 DEST, 0..2 on a Blackhole fp32 DEST; see the note on exp_tile), and exp_tile_init
    // overwrites the reciprocal constant set here. Restoring that call needs exp_tile_init and
    // sfpu_reciprocal_init re-run inside the loop, each directly before its tile call.
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
#endif

    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        sub_tiles(in0_dfb, in1_dfb, i, i, 0);
#ifdef ARCH_QUASAR
        sigmoid_tile(0);  // full-tile accurate sigmoid(in0-in1); only col 0 is consumed downstream
#else
        // Restoring this exp_tile call needs exp_tile_init and sfpu_reciprocal_init re-run per iteration;
        // see the sfpu_reciprocal_init comment above the loop.
        // exp_tile<false, true /*SCALE_EN*/>(0, (int)VectorMode::C, (uint16_t)0xBF80 /*bf16(-1.0) scale*/);
        MATH((exp_tile_first_column<false /*APPROX_MODE*/, (uint16_t)0xBF80 /*bf16(-1.0) scale*/>(0)));
        // add_unary_tile(0 /*dst_index*/, 0x3F800000); // Call the macro directly to get access to VectorMode argument
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binop_with_scalar,
            (APPROX, ADD_UNARY, 8 /* ITERATIONS */, DST_ACCUM_MODE),
            0 /*dst_index*/,
            VectorMode::C,
            0x3F800000 /*scalar*/));
        MATH((recip_tile_first_column(0 /*dst_index*/)));  // WH/BH fused fast path
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_dfb);
        tile_regs_release();
    }
    dfb_out.push_back(num_tiles);
}

#if defined(TRISC_MATH) && !defined(ARCH_QUASAR)
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void softplus_tile_first_column(uint32_t idst, uint beta, uint beta_reciprocal, uint threshold) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_softplus_first_column,
        (is_fp32_dest_acc_en),
        idst,
        VectorMode::C,
        beta,
        beta_reciprocal,
        threshold);
}
#endif

template <typename In0DFB, typename In1DFB, typename OutDFB>
void logsigmoid_sub(In0DFB& dfb_in0, In1DFB& dfb_in1, OutDFB& dfb_out, uint32_t num_tiles) {
    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    const uint32_t out_dfb = dfb_out.get_id();
    // out_dfb = logsigmoid(in0_dfb - in1_dfb)
    // Implemented as softplus for numerical stability. logsigmoid(x) = -softplus(-x)
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(num_tiles);
    dfb_out.reserve_back(num_tiles);
    sub_init(in0_dfb, in1_dfb);
    softplus_tile_init();
    constexpr uint32_t const_1_fp32 = 0x3F800000;
    constexpr uint32_t const_20_fp32 = 0x41A00000;

    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        // Negate input to softplus by swapping inputs to sub
        sub_tiles(in1_dfb, in0_dfb, i, i, 0);
        // softplus_tile(0, 0x3F800000, 0x3F800000, 0x41A00000);  // beta, beta_reciprocal, threshold
        // MATH((llk_math_eltwise_unary_sfpu_softplus<APPROX>(
        //     0,
        //     const_1_fp32 /*beta*/,
        //     const_1_fp32 /*beta_reciprocal*/,
        //     const_20_fp32 /*threshold*/,
        //     (int)VectorMode::C)));

#ifdef ARCH_QUASAR
        // Generic full-tile softplus; only col 0 is consumed downstream.
        softplus_tile(0, const_1_fp32, const_1_fp32, const_20_fp32);
#else
        MATH((softplus_tile_first_column(0, const_1_fp32, const_1_fp32, const_20_fp32)));  // WH/BH fused fast path
#endif
        // Negate the output of softplus
        negative_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_dfb);
        tile_regs_release();
    }
    dfb_out.push_back(num_tiles);
}

/**
 * out_dfb = in0_dfb - in1_dfb
 * Compile with size optimization to prevent binary size exceeding the limit.
 */
template <typename In0DFB, typename In1DFB, typename OutDFB>
__attribute__((optimize("Os"))) void sub_block(In0DFB& dfb_in0, In1DFB& dfb_in1, OutDFB& dfb_out, uint32_t num_tiles) {
    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    const uint32_t out_dfb = dfb_out.get_id();
    dfb_in0.wait_front(num_tiles);
    dfb_in1.wait_front(num_tiles);
    dfb_out.reserve_back(num_tiles);
    sub_init(in0_dfb, in1_dfb);

    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        sub_tiles(in0_dfb, in1_dfb, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_dfb);
        tile_regs_release();
    }
    dfb_out.push_back(num_tiles);
}

/**
 * out_dfb = in0_dfb @ in1_dfb (+ prev_dfb * bcast_cols(emd_dfb) when rescale, accumulated onto the matmul
 * result in DST; the caller waits for and pops prev and emd)
 */
template <
    typename In0DFB,
    typename In1DFB,
    typename OutDFB,
    typename MaskDFB = DataflowBufferAnyPattern,
    typename ZeroDFB = DataflowBufferAnyPattern,
    typename PrevDFB = DataflowBufferAnyPattern,
    typename EmdDFB = DataflowBufferAnyPattern>
ALWI void matmul_blocks(
    In0DFB& dfb_in0,
    In1DFB& dfb_in1,
    OutDFB& dfb_out,
    const uint32_t& M,
    const uint32_t& N,
    const uint32_t& K,
    const uint32_t& num_blocks,
    const uint32_t& in0_num_subblocks,
    const uint32_t& in1_num_subblocks,
    const uint32_t& in0_block_w,
    const uint32_t& subblock_h,
    const uint32_t& subblock_w,
    const bool& transpose,
    const bool& add_mask = false,
    MaskDFB* dfb_mask = nullptr,
    ZeroDFB* dfb_zero = nullptr,
    const bool rescale = false,
    PrevDFB* dfb_prev = nullptr,
    EmdDFB* dfb_emd = nullptr) {
    // precondition: in0_dfb has M*K produced
    // precondition: in1_dfb has K*N produced
    // postcondition: in0_dfb is full, in1_dfb is empty
    // postcondition: out_dfb has M*N produced

    const uint32_t in0_dfb = dfb_in0.get_id();
    const uint32_t in1_dfb = dfb_in1.get_id();
    const uint32_t out_dfb = dfb_out.get_id();

    matmul_block_init(
        in0_dfb,
        in1_dfb,
        transpose /*transpose*/,
        subblock_w /*ct_dim*/,
        subblock_h /*rt_dim*/,
        in0_block_w /*kt_dim*/);

    const uint32_t output_num_tiles = M * N;
    const uint32_t out_subblock_num_tiles = subblock_h * subblock_w;
    const uint32_t in0_subblock_all_cols_num_tiles = subblock_h * N;

    uint32_t in0_index_offset = 0;

    const uint32_t in0_subblock_num_tiles = subblock_h * in0_block_w;
    uint32_t in0_wait_tiles = in0_subblock_num_tiles;

    reconfig_data_format(in1_dfb, in0_dfb);
    dfb_in1.wait_front(K * N);
    dfb_out.reserve_back(output_num_tiles);

    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; ++in0_subblock) {
        dfb_in0.wait_front(in0_wait_tiles);
        uint32_t in1_index_offset = 0;
        for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; ++in1_subblock) {
            tile_regs_acquire();

            uint32_t dst_index = 0;
            uint32_t in0_index = in0_index_offset;
            uint32_t in1_index = in1_index_offset;

            for (uint32_t inner_dim = 0; inner_dim < in0_block_w; inner_dim++) {
                matmul_block(
                    in0_dfb, in1_dfb, in0_index, in1_index, dst_index, transpose, subblock_w, subblock_h, in0_block_w);
                in0_index++;
                in1_index += N;
            }
            if (add_mask) {
                const uint32_t mask_dfb = dfb_mask->get_id();
                const uint32_t zero_dfb = dfb_zero->get_id();
                dfb_mask->wait_front(out_subblock_num_tiles);
                dfb_zero->wait_front(1);
                reconfig_data_format(zero_dfb, mask_dfb);
                add_init(zero_dfb, mask_dfb, true);
                for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                    add_tiles(zero_dfb, mask_dfb, 0, i, i);
                }
                reconfig_data_format(in1_dfb, in0_dfb);
                matmul_block_init(in0_dfb, in1_dfb, transpose, subblock_w, subblock_h, in0_block_w);
            }
            if (rescale) {
                const uint32_t prev_dfb = dfb_prev->get_id();
                const uint32_t emd_dfb = dfb_emd->get_id();
                reconfig_data_format(prev_dfb, emd_dfb);
                mul_bcast_cols_init(prev_dfb, emd_dfb, true /*acc_to_dest*/);
                uint32_t dst_idx = 0;
                for (uint32_t r = 0; r < subblock_h; r++) {
                    const uint32_t row = in0_subblock * subblock_h + r;
                    for (uint32_t c = 0; c < subblock_w; c++) {
                        mul_tiles_bcast_cols(prev_dfb, emd_dfb, row * N + in1_index_offset + c, row, dst_idx++);
                    }
                }
                reconfig_data_format(in1_dfb, in0_dfb);
                matmul_block_init(in0_dfb, in1_dfb, transpose, subblock_w, subblock_h, in0_block_w);
            }
            tile_regs_commit();
            tile_regs_wait();
            uint32_t dst_idx = 0;
            uint32_t out_col_offset = in1_subblock * subblock_w;
            for (uint32_t r = 0; r < subblock_h; r++) {
                uint32_t out_row_offset = r * N;
                for (uint32_t c = 0; c < subblock_w; c++) {
                    pack_tile<true>(dst_idx, out_dfb, out_row_offset + out_col_offset + c);
                    dst_idx++;
                }
            }
            tile_regs_release();
            in1_index_offset += subblock_w;
        }
        in0_index_offset += subblock_h * in0_block_w;
        in0_wait_tiles += in0_subblock_num_tiles;
        // Somewhat granularize the push of in0 subblocks
        dfb_out.push_back(in0_subblock_all_cols_num_tiles);
    }
    dfb_in1.pop_front(K * N);
}

template <uint32_t M, typename In1DFB, typename OutDFB>
void matmul_reduce(In1DFB& dfb_in1, OutDFB& dfb_out) {
    const uint32_t in1_dfb = dfb_in1.get_id();
    const uint32_t out_dfb = dfb_out.get_id();
    // precondition: in0_dfb has M*K produced
    // precondition: in1_dfb has K*N produced
    // postcondition: in0_dfb is full, in1_dfb is empty
    // postcondition: out_dfb has M*N produced

    constexpr uint32_t N = 1;  // Result of reduce is 1 column
    constexpr uint32_t in0_block_w = N;
    constexpr uint32_t subblock_w = N;
    // Reuse the Sq_chunk_t granularity chosen for sub_exp_block
#ifdef STATS_GRANULARITY
    constexpr uint32_t subblock_h = STATS_GRANULARITY;
    constexpr uint32_t in0_num_subblocks = M / STATS_GRANULARITY;
#else
    constexpr uint32_t subblock_h = 1;
    constexpr uint32_t in0_num_subblocks = M;
#endif

    /**
     * Use matmul on Mx1 input to reduce rows within tile to produce Mx1 output.
     */

    // matmul_block_init validates the live reverse-order unpacker setup
    // (in1_dfb -> SrcA, out_dfb -> SrcB), so establish it before init.
    reconfig_data_format(in1_dfb, out_dfb);
    matmul_block_init(
        out_dfb, in1_dfb, 0 /*transpose*/, subblock_w /*ct_dim*/, subblock_h /*rt_dim*/, in0_block_w /*kt_dim*/);

    constexpr uint32_t output_num_tiles = M * N;
    constexpr uint32_t out_subblock_num_tiles = subblock_h * subblock_w;

    pack_reconfig_out(out_dfb);
    dfb_in1.wait_front(N);
    dfb_out.wait_front(M);

    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; ++in0_subblock) {
        tile_regs_acquire();

        uint32_t dst_index = 0;
        uint32_t in0_index = 0;
        uint32_t in1_index = 0;

        matmul_block(out_dfb, in1_dfb, in0_index, in1_index, dst_index, 0, subblock_w, subblock_h, in0_block_w);

        tile_regs_commit();
        dfb_out.pop_front(subblock_h);
        // In-place: reserve before packing. On Quasar the POP (unpack thread) and PUSH (pack thread)
        // land on the tile counter asynchronously; without this WAIT_FREE the PUSH can beat the POP
        // and overflow a DFB sized to exactly subblock_h (the sink path's 1-tile sum_A/sum_B).
        dfb_out.reserve_back(subblock_h);

        tile_regs_wait();
        for (uint32_t i = 0; i < subblock_h; i++) {
            pack_tile(i, out_dfb);
        }
        tile_regs_release();
        dfb_out.push_back(subblock_h);
    }
}

/**
 * Batch-stamp a single tile onto a range of positions in out_dfb using L1 accumulate.
 * Caller must have already called copy_init and llk_pack_reconfig_l1_acc(1).
 *
 * @tparam dst_batch  Max tiles per DST cycle (DST register capacity, typically 8 for fp16b half-sync).
 */
template <uint32_t dst_batch>
void stamp_tile_range_l1_acc(
    uint32_t src_dfb, uint32_t src_tile_idx, uint32_t out_dfb, uint32_t out_offset, uint32_t count) {
    for (uint32_t base = 0; base < count; base += dst_batch) {
        uint32_t batch = (count - base < dst_batch) ? (count - base) : dst_batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < batch; i++) {
            copy_tile(src_dfb, src_tile_idx, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < batch; i++) {
            pack_tile<true>(i, out_dfb, out_offset + base + i);
        }
        tile_regs_release();
    }
}

template <uint32_t dst_batch>
void apply_padded_mask_lightweight_runtime(
    uint32_t neginf_dfb,
    uint32_t neginf_tile_idx,
    uint32_t out_dfb,
    uint32_t num_padded,
    uint32_t num_cols,
    uint32_t num_rows,
    uint32_t row_base = 0) {  // first out_dfb tile-row of this query band; nonzero when heads span >1 DEST band
    uint32_t start = num_cols - num_padded;

    reconfig_data_format_srca(neginf_dfb);
    pack_reconfig_out(out_dfb);
    copy_init(neginf_dfb);
    PACK((llk_pack_reconfig_l1_acc(1)));

    for (uint32_t row = 0; row < num_rows; row++) {
        stamp_tile_range_l1_acc<dst_batch>(
            neginf_dfb, neginf_tile_idx, out_dfb, (row_base + row) * num_cols + start, num_padded);
    }

    PACK((llk_pack_reconfig_l1_acc(0)));
}

/**
 * Lightweight partial mask: L1-accumulate a partial mask tile (0 for valid, -inf for padded columns)
 * onto the boundary tile position in out_dfb. The partial tile is permanently fronted in the DFB.
 *
 * @param mask_dfb          DFB holding mask tiles, permanently fronted
 * @param partial_tile_idx Index of the partial tile within the DFB
 * @param out_dfb           QK intermediate DFB (already wait-fronted)
 * @param boundary_col     Column index within the chunk where the boundary tile is
 * @param num_cols         Total K tiles per row (Sk_chunk_t)
 * @param num_rows         Q tiles per chunk (Sq_chunk_t)
 */
void apply_partial_mask_lightweight(
    uint32_t mask_dfb,
    uint32_t partial_tile_idx,
    uint32_t out_dfb,
    uint32_t boundary_col,
    uint32_t num_cols,
    uint32_t num_rows,
    uint32_t row_base = 0) {  // first out_dfb tile-row of this query band; nonzero when heads span >1 DEST band
    reconfig_data_format_srca(mask_dfb);
    pack_reconfig_out(out_dfb);
    copy_init(mask_dfb);
    PACK((llk_pack_reconfig_l1_acc(1)));

    for (uint32_t row = 0; row < num_rows; row++) {
        tile_regs_acquire();
        copy_tile(mask_dfb, partial_tile_idx, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, out_dfb, (row_base + row) * num_cols + boundary_col);
        tile_regs_release();
    }

    PACK((llk_pack_reconfig_l1_acc(0)));
}

/**
 * Lightweight causal mask: stamps neginf and diagonal tiles onto QKT using L1 accumulate.
 *
 * For Q tile-row i (0..num_rows-1) processing K chunk starting at k_start_tile:
 *   diag_col = q_start_tile + i - k_start_tile
 *   - diag_col < 0:           entire row above diagonal -> stamp neginf on all num_cols tiles
 *   - 0 <= diag_col < num_cols: diagonal tile at col diag_col, neginf at cols diag_col+1..num_cols-1
 *   - diag_col >= num_cols:     entire row below diagonal -> no mask needed
 */
template <uint32_t dst_batch>
void apply_causal_mask_lightweight(
    uint32_t mask_dfb,
    uint32_t neginf_idx,
    uint32_t diag_idx,
    uint32_t out_dfb,
    uint32_t q_start_tile,
    uint32_t k_start_tile,
    uint32_t num_rows,
    uint32_t num_cols,
    uint32_t straddle_col = 0,
    uint32_t straddle_jump = 0) {
    reconfig_data_format_srca(mask_dfb);
    pack_reconfig_out(out_dfb);
    copy_init(mask_dfb);
    PACK((llk_pack_reconfig_l1_acc(1)));

    for (uint32_t row = 0; row < num_rows; row++) {
        uint32_t row_offset = row * num_cols;
        const int32_t q_pos = static_cast<int32_t>(q_start_tile + row);

        if (straddle_col == 0) {
            // Fast path: K coords contiguous across cols.
            int32_t diag_col = q_pos - static_cast<int32_t>(k_start_tile);
            if (diag_col < 0) {
                // Entire row above diagonal -> stamp all neginf
                stamp_tile_range_l1_acc<dst_batch>(mask_dfb, neginf_idx, out_dfb, row_offset, num_cols);
            } else if (static_cast<uint32_t>(diag_col) < num_cols) {
                // Stamp the diagonal tile
                tile_regs_acquire();
                copy_tile(mask_dfb, diag_idx, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, out_dfb, row_offset + static_cast<uint32_t>(diag_col));
                tile_regs_release();

                // Stamp neginf tiles to the right of diagonal
                uint32_t neginf_start = static_cast<uint32_t>(diag_col) + 1;
                if (neginf_start < num_cols) {
                    stamp_tile_range_l1_acc<dst_batch>(
                        mask_dfb, neginf_idx, out_dfb, row_offset + neginf_start, num_cols - neginf_start);
                }
            }
            // else: diag_col >= num_cols -> entire row below diagonal, no mask needed
        } else {
            // Chunked-prefill straddle: K coord jumps by straddle_jump at col >= straddle_col
            // (the K-chunk crosses a slab boundary). Evaluate per-col.
            for (uint32_t col = 0; col < num_cols; col++) {
                int32_t k_pos = static_cast<int32_t>(k_start_tile) + static_cast<int32_t>(col);
                if (col >= straddle_col) {
                    k_pos += static_cast<int32_t>(straddle_jump);
                }
                if (k_pos > q_pos) {
                    stamp_tile_range_l1_acc<dst_batch>(mask_dfb, neginf_idx, out_dfb, row_offset + col, 1);
                } else if (k_pos == q_pos) {
                    tile_regs_acquire();
                    copy_tile(mask_dfb, diag_idx, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, out_dfb, row_offset + col);
                    tile_regs_release();
                }
            }
        }
    }

    PACK((llk_pack_reconfig_l1_acc(0)));
}

/**
 * Context for lightweight mask application.
 * All mask tiles reside in a single DFB. This struct stores the pre-resolved mask metadata used when
 * lightweight masking is enabled; enablement itself is controlled by the `lightweight_mask_enabled`
 * template parameter(s), not by default-constructing this context.
 */
struct LightweightMaskContext {
    bool is_causal = false;                       // Causal masking active for this context instance
    uint32_t neginf_tile_idx = 0;                 // Index of -inf tile in the mask DFB
    uint32_t causal_diag_tile_idx = 0;            // Index of causal diagonal tile in the mask DFB
    uint32_t primary_diag_tile_idx = 0;           // Causal diagonal, or sliding-window trailing-primary tile
    uint32_t sliding_leading_prev_tile_idx = 0;   // Index of previous sliding-window leading tile
    uint32_t sliding_leading_tile_idx = 0;        // Index of current sliding-window leading tile in the mask DFB
    uint32_t sliding_trailing_next_tile_idx = 0;  // Index of next sliding-window trailing tile
    uint32_t global_n_padded_tiles = 0;           // Fully padded K tile columns for global_n chunk
    uint32_t local_n_padded_tiles = 0;            // Fully padded K tile columns for local_n chunk
    uint32_t joint_n_padded_tiles = 0;            // Fully padded K tile columns for joint_l chunk
    uint32_t global_n_partial_col = 0;            // Column within tile where global_n padding starts (0 = no partial)
    uint32_t joint_l_partial_col = 0;             // Column within tile where joint_l padding starts (0 = no partial)
    uint32_t global_n_partial_tile_idx = 0;       // Index of global_n partial tile in the mask DFB
    uint32_t joint_l_partial_tile_idx = 0;        // Index of joint_l partial tile in the mask DFB
    uint32_t straddle_num_padded_tiles = 0;       // Trailing -inf tiles on straddle chunk (0 = inactive)
    uint32_t straddle_mask_chunk_id = 0;          // K chunk index where straddle mask applies

    /**
     * Resolve which mask type applies for a given K chunk and return pre-resolved params.
     * Called once per K chunk; the resolved values are then used per subblock.
     */
    void resolve_for_chunk(
        uint32_t Sk_chunk_t,
        uint32_t k_chunk,
        uint32_t num_local_k_chunks,
        bool ring_iter_needs_global_n_mask,
        bool ring_iter_needs_joint_n_mask,
        bool local_n_needs_masking,
        uint32_t global_n_mask_chunk_id,
        uint32_t local_n_mask_chunk_id,
        uint32_t joint_n_mask_chunk_id,
        uint32_t& out_num_padded,
        uint32_t& out_boundary_col,
        uint32_t& out_partial_tile_idx,
        bool& out_has_partial) const {
        out_num_padded = 0;
        out_has_partial = false;
        out_boundary_col = 0;
        out_partial_tile_idx = 0;

        if (ring_iter_needs_global_n_mask && k_chunk == global_n_mask_chunk_id) {
            out_num_padded = global_n_padded_tiles;
            out_has_partial = (global_n_partial_col > 0);
            out_boundary_col = Sk_chunk_t - out_num_padded - (out_has_partial ? 1 : 0);
            out_partial_tile_idx = global_n_partial_tile_idx;
        } else if (local_n_needs_masking && k_chunk == local_n_mask_chunk_id) {
            out_num_padded = local_n_padded_tiles;
        } else if (ring_iter_needs_joint_n_mask && (k_chunk - num_local_k_chunks) == joint_n_mask_chunk_id) {
            out_num_padded = joint_n_padded_tiles;
            out_has_partial = (joint_l_partial_col > 0);
            out_boundary_col = Sk_chunk_t - out_num_padded - (out_has_partial ? 1 : 0);
            out_partial_tile_idx = joint_l_partial_tile_idx;
        } else if (straddle_num_padded_tiles > 0 && k_chunk == straddle_mask_chunk_id) {
            out_num_padded = straddle_num_padded_tiles;
        }
    }

    /**
     * Apply the lightweight mask for a given K chunk (non-streaming path).
     * When is_causal: applies causal stamp, then also applies padding stamp if this K chunk has padding.
     * When !is_causal: applies padding stamp only.
     * L1-accumulate stamps are additive, so applying both is safe (-inf + -inf = -inf, -inf + 0 = -inf).
     *
     * @tparam dst_size  DST register capacity (8 for fp16b half-sync, 4 for fp32_dest_acc).
     */
    template <uint32_t dst_size>
    void apply(
        uint32_t dfb_mask_in,
        uint32_t dfb_qk_im,
        uint32_t Sk_chunk_t,
        uint32_t Sq_chunk_t,
        uint32_t k_chunk,
        uint32_t num_local_k_chunks,
        bool ring_iter_needs_global_n_mask,
        bool ring_iter_needs_joint_n_mask,
        bool local_n_needs_masking,
        uint32_t global_n_mask_chunk_id,
        uint32_t local_n_mask_chunk_id,
        uint32_t joint_n_mask_chunk_id,
        uint32_t q_start_tile,
        uint32_t k_start_tile,
        uint32_t straddle_col = 0,
        uint32_t straddle_jump = 0) const {
        if (is_causal) {
            apply_causal_mask_lightweight<dst_size>(
                dfb_mask_in,
                neginf_tile_idx,
                causal_diag_tile_idx,
                dfb_qk_im,
                q_start_tile,
                k_start_tile,
                Sq_chunk_t,
                Sk_chunk_t,
                straddle_col,
                straddle_jump);
        }

        // Apply padding stamp (also when is_causal — the causal stamp doesn't handle K padding).
        uint32_t num_padded, boundary_col, partial_tile_idx;
        bool has_partial;
        resolve_for_chunk(
            Sk_chunk_t,
            k_chunk,
            num_local_k_chunks,
            ring_iter_needs_global_n_mask,
            ring_iter_needs_joint_n_mask,
            local_n_needs_masking,
            global_n_mask_chunk_id,
            local_n_mask_chunk_id,
            joint_n_mask_chunk_id,
            num_padded,
            boundary_col,
            partial_tile_idx,
            has_partial);

        if (has_partial) {
            apply_partial_mask_lightweight(
                dfb_mask_in, partial_tile_idx, dfb_qk_im, boundary_col, Sk_chunk_t, Sq_chunk_t);
        }
        if (num_padded > 0) {
            apply_padded_mask_lightweight_runtime<dst_size>(
                dfb_mask_in, neginf_tile_idx, dfb_qk_im, num_padded, Sk_chunk_t, Sq_chunk_t);
        }
    }
};

enum SDPAType {
    STANDARD = 0,
    JOINT = 1,
    RING = 2,
};

/******************************************************************************
 *                             SDPA INNER LOOP                                *
 ******************************************************************************/
/**
 * Use the specialized wrapper functions below instead of calling this directly.
 *
 * Template Parameters:
 * @tparam sdpa_type - SDPA variant: STANDARD, JOINT, or RING
 * @tparam dfb_qk_im - QK intermediate buffer
 * @tparam dfb_identity_scale_in - Identity scale buffer
 * @tparam dfb_attention_sink - Attention sink buffer
 * @tparam dfb_scale_in - Scale buffer
 * @tparam Sq_chunk_t - Query chunk size in tiles
 * @tparam Sk_chunk_t - Key chunk size in tiles
 * @tparam DHt - Head dimension in tiles
 * @tparam vDHt - Value head dimension in tiles
 * @tparam use_attention_sink - Whether to use attention sink
 * @tparam is_causal - Whether to use causal masking
 * @tparam use_provided_mask - Whether to use user-provided mask
 * @tparam use_padded_mask - Whether to use padding mask
 * @tparam use_joint_mask - Whether to use joint mask
 * @tparam is_chunked - Whether query is chunked
 * @tparam scale_fp32 - FP32 scale factor
 * @tparam sliding_window_size - Sliding window attention size
 * @tparam lightweight_mask_enabled - Enables the lightweight mask path (compile-time gated)
 *
 * Runtime Parameters:
 * @param Skt - Sequence length in tiles
 * @param qk_in0_block_w - QK matmul block width
 * @param qk_subblock_w - QK matmul subblock width
 * @param qk_subblock_h - QK matmul subblock height
 * @param qk_in0_num_subblocks - QK input0 subblocks
 * @param qk_in1_num_subblocks - QK input1 subblocks
 * @param qk_num_blocks - QK number of blocks
 * @param out_in0_block_w - Output matmul block width
 * @param out_subblock_w - Output matmul subblock width
 * @param out_subblock_h - Output matmul subblock height
 * @param out_in0_num_subblocks - Output input0 subblocks
 * @param out_in1_num_subblocks - Output input1 subblocks
 * @param out_num_blocks - Output number of blocks
 * @param iter_q_start - Query iteration start
 * @param iter_q_end - Query iteration end
 * @param q_num_chunks - Total query chunks
 * @param local_q_start - Local query start
 * @param chunked_q_chunk_offset - Chunked query offset
 * @param iter_k_chunk_start - Key chunk iteration start
 * @param iter_k_chunk_end - Key chunk iteration end
 * @param q_chunk_tiles - Query chunk tiles
 * @param k_chunk_tiles - Key chunk tiles
 * @param qk_chunk_tiles - QK chunk tiles
 * @param out_chunk_tiles - Output chunk tiles
 * @param mask_chunk_0 - First mask chunk index
 * @param mask_chunk_1 - Second mask chunk index
 * @param ring_iter - Ring iteration index
 * @param ring_id - Ring ID
 * @param num_local_k_chunks - Number of K chunks stored locally on this device (used in Ring SDPA)
 * @param local_padded_Nt - Padded sequence length in tiles for local K/V chunks on this device
 * @param logical_nt - Logical (unpadded) sequence length in tiles for K/V
 * @param ring_iter_needs_global_n_mask - Whether current ring iteration requires global N masking
 * @param ring_iter_needs_joint_n_mask - Whether current ring iteration requires joint N masking
 * @param local_n_needs_masking - Whether local N dimension requires masking
 * @param global_n_mask_chunk_id - K chunk index where global N mask should be applied
 * @param local_n_mask_chunk_id - K chunk index where local N mask should be applied
 * @param joint_n_mask_chunk_id - K chunk index where joint N mask should be applied (relative to joint chunks)
 * @param dfb_q_in - Query input buffer
 * @param dfb_k_in - Key input buffer
 * @param dfb_v_in - Value input buffer
 * @param dfb_mask_in - Mask input buffer
 * @param dfb_col_identity - Column identity buffer
 * @param dfb_out_im_A - Output intermediate buffer A
 * @param dfb_out_im_B - Output intermediate buffer B
 * @param dfb_max_A - Max buffer A
 * @param dfb_max_B - Max buffer B
 * @param dfb_sum_A - Sum buffer A
 * @param dfb_sum_B - Sum buffer B
 * @param dfb_exp_max_diff - Exp max diff buffer
 * @param dfb_lse_in - LSE input buffer
 * @param dfb_lse_out - LSE output buffer
 * @param dfb_prev_out - Previous output buffer
 * @param dfb_out - Output buffer
 */
template <
    SDPAType sdpa_type,
    uint32_t dfb_qk_im,
    uint32_t dfb_identity_scale_in,
    uint32_t dfb_attention_sink,
    uint32_t dfb_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t NH,
    uint32_t DHt,
    uint32_t vDHt,
    bool use_attention_sink,
    bool use_provided_mask,
    bool use_padded_mask,
    bool use_joint_mask,
    bool is_chunked,
    uint32_t scale_fp32,
    uint32_t sliding_window_size,
    bool lightweight_mask_enabled = false,
    bool chunked_enabled = false,
    uint32_t chunked_q_local_padded_Nt = 0,
    uint32_t chunked_chunk_size_t = 0,
    bool use_windowed_narrowing = false,
    uint32_t dfb_windowed_k_range = 0,
    typename QInDFB,
    typename KInDFB,
    typename VInDFB,
    typename MaskInDFB,
    typename ColIdentityDFB,
    typename OutImADFB,
    typename OutImBDFB,
    typename MaxADFB,
    typename MaxBDFB,
    typename SumADFB,
    typename SumBDFB,
    typename ExpMaxDiffDFB,
    typename LseInDFB,
    typename LseOutDFB,
    typename PrevOutDFB,
    typename OutDFB,
    typename QkImDFB,
    typename IdentityScaleInDFB,
    typename AttentionSinkDFB,
    typename ScaleInDFB,
    typename WindowedKRangeDFB>
void sdpa_inner_loop(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t qk_num_blocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t out_num_blocks,
    const uint32_t iter_q_start,
    const uint32_t iter_q_end,
    const uint32_t q_num_chunks,
    const uint32_t local_q_start,
    const uint32_t chunked_q_chunk_offset,
    const uint32_t iter_k_chunk_start,
    const uint32_t iter_k_chunk_end,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t v_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t mask_chunk_0,
    const uint32_t mask_chunk_1,
    const uint32_t ring_iter,
    const uint32_t ring_id,
    const uint32_t num_local_k_chunks,
    const uint32_t local_padded_Nt,
    const uint32_t logical_nt,
    const bool ring_iter_needs_global_n_mask,
    const bool ring_iter_needs_joint_n_mask,
    const bool local_n_needs_masking,
    const uint32_t global_n_mask_chunk_id,
    const uint32_t local_n_mask_chunk_id,
    const uint32_t joint_n_mask_chunk_id,
    QInDFB& dfb_q_in_obj,
    KInDFB& dfb_k_in_obj,
    VInDFB& dfb_v_in_obj,
    MaskInDFB& dfb_mask_in_obj,
    ColIdentityDFB& dfb_col_identity_obj,
    OutImADFB& dfb_out_im_A_obj,
    OutImBDFB& dfb_out_im_B_obj,
    MaxADFB& dfb_max_A_obj,
    MaxBDFB& dfb_max_B_obj,
    SumADFB& dfb_sum_A_obj,
    SumBDFB& dfb_sum_B_obj,
    ExpMaxDiffDFB& dfb_exp_max_diff_obj,
    LseInDFB& dfb_lse_in_obj,
    LseOutDFB& dfb_lse_out_obj,
    PrevOutDFB& dfb_prev_out_obj,
    OutDFB& dfb_out_obj,
    QkImDFB& dfb_qk_im_obj,
    IdentityScaleInDFB& dfb_identity_scale_in_obj,
    AttentionSinkDFB& dfb_attention_sink_obj,
    ScaleInDFB& dfb_scale_in_obj,
    WindowedKRangeDFB& dfb_windowed_k_range_obj,
    const LightweightMaskContext& lw_mask = {},
    const bool is_causal = false,
    const bool is_balanced = false,
    const bool use_zigzag_balancing = false,
    const bool is_last_ring_iter = true,
    const ChunkedContext& chunked = {}) {
    // All DFB objects are owned by kernel_main; the ping-pong aliases below are pointers to them.
    const uint32_t dfb_q_in = dfb_q_in_obj.get_id();
    const uint32_t dfb_k_in = dfb_k_in_obj.get_id();
    const uint32_t dfb_v_in = dfb_v_in_obj.get_id();
    const uint32_t dfb_mask_in = dfb_mask_in_obj.get_id();
    const uint32_t dfb_exp_max_diff = dfb_exp_max_diff_obj.get_id();
    constexpr uint32_t dst_size = compute_kernel_lib::DEST_AUTO_LIMIT;
    uint32_t KV_chunks_processed_in_iter = 0;
    const uint32_t q_per_core = iter_q_end - iter_q_start;

    for (uint32_t q_iter = iter_q_start; q_iter < iter_q_end; ++q_iter) {
        uint32_t q_start_tile = 0;    // First tile of Q chunk (tile units, both STANDARD and RING)
        uint32_t q_high_tile = 0;     // STANDARD: upper tile bound for K iteration
        uint32_t causal_k_limit = 0;  // RING: K-chunk index beyond which all K is above the diagonal
        if constexpr (sdpa_type == STANDARD) {
            const uint32_t linear_q_chunk = local_q_start + (q_iter - iter_q_start);
            // Mod is a no-op when the input is per-head ([0, q_num_chunks)) and extracts the
            // per-head q_chunk when it's a flat global index (global Q scheduling spans heads).
            uint32_t q_chunk = remap_q_index(linear_q_chunk, q_num_chunks, use_zigzag_balancing) % q_num_chunks;
            // Get Q chunk
            if constexpr (is_chunked) {
                q_chunk = chunked_q_chunk_offset + q_chunk;
            }
            q_start_tile = q_chunk * Sq_chunk_t;
            if (is_causal) {
                // Clamp to total K-tile extent. Mirrors reader_interleaved's clamp; without
                // both, the reader and compute disagree on K-chunk count when Q-chunk extends
                // past total K (Sq_chunk_t > Skt) → DFB deadlock.
                const uint32_t q_high_unclamped = q_start_tile + Sq_chunk_t;
                q_high_tile = q_high_unclamped < Skt ? q_high_unclamped : Skt;
            } else {
                q_high_tile = Skt;
            }
        } else if (sdpa_type == RING) {
            uint32_t q_chunk = remap_q_index(q_iter, q_num_chunks, use_zigzag_balancing) % q_num_chunks;

            if constexpr (chunked_enabled) {
                // Absolute Q tile row. Diag stamp masks K past Q's range; logical_n skip handles K past the cache.
                q_start_tile =
                    chunked.q_start_idx_t + chunked.ring_index * chunked_q_local_padded_Nt + q_chunk * Sq_chunk_t;
            } else if (is_causal) {
                q_start_tile = q_chunk * Sq_chunk_t;
                causal_k_limit = (q_start_tile + Sq_chunk_t + Sk_chunk_t - 1) / Sk_chunk_t;
            }
            if (is_balanced && (q_chunk < q_num_chunks / 2)) {
                continue;
            }
        }  // If ring attention

        // Set up ping pong buffers.
        // STANDARD (no attention sink) keeps the running sum in a single DFB (dfb_sum_A; the factory
        // drops dfb_sum_B and aliases it to dfb_sum_A). Each K chunk after the first,
        // rescale_sum_into_reserved writes prev * emd into Sq_chunk_t tiles reserved behind prev,
        // sub_exp_block_bcast_cols_inplace L1-accumulates the new partial sums onto them and pushes, and
        // prev is popped, so the sum moves around the ring. The ring depth is a multiple of Sq_chunk_t,
        // so a block never wraps (WH offset reads do not wrap). Runs on WH too. JOINT/RING, the
        // streaming path, and the attention-sink block keep two separate sum DFBs. Max stays a separate
        // two-DFB ping-pong on every path.
        constexpr bool merged_sum = (sdpa_type == STANDARD) && !use_attention_sink;
        auto* alias_prev_sum = &dfb_sum_A_obj;
        auto* alias_cur_sum = merged_sum ? &dfb_sum_A_obj : &dfb_sum_B_obj;
        auto* alias_prev_max = &dfb_max_A_obj;
        auto* alias_cur_max = &dfb_max_B_obj;
        auto* alias_mm2_prev_out = &dfb_out_im_A_obj;
        auto* alias_mm2_cur_out = &dfb_out_im_B_obj;

        uint32_t k_chunk_end;
        if constexpr (sdpa_type == STANDARD) {
            // loop while k_low < q_high => (k_chunk * Sk_chunk_t) < q_high_tile.
            k_chunk_end = (q_high_tile + Sk_chunk_t - 1) / Sk_chunk_t;
        } else {  // RING or JOINT.
            k_chunk_end = iter_k_chunk_end;
        }

        // Windowed K-range narrowing: this Q chunk's [k_lo, k_hi) comes from the reader's ctrl DFB —
        // read via the UNPACK mailbox so all three TRISCs agree — and overrides BOTH bounds. The
        // reader streams exactly this many K/V chunks and the writer produces exactly this many mask
        // chunks; any disagreement deadlocks the DFBs.
        uint32_t k_chunk_start = iter_k_chunk_start;
        if constexpr (use_windowed_narrowing) {
            dfb_windowed_k_range_obj.wait_front(1);
            k_chunk_start = ckernel::read_tile_value(dfb_windowed_k_range, 0, 0);
            k_chunk_end = ckernel::read_tile_value(dfb_windowed_k_range, 0, 1);
            // read_tile_value is a plain L1 load (no UNPACR), so this wait_front->pop_front
            // is bare; dummy_unpack issues an UNPACR_NOP that orders POP after WAIT.
            dummy_unpack(dfb_windowed_k_range);
            dfb_windowed_k_range_obj.pop_front(1);
        }

        uint32_t processed_k_chunks = 0;

        for (uint32_t k_chunk = k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
            uint32_t kv_global_start_tile = 0;  // RING only: abs K-tile index of this k_chunk's start
            if constexpr (sdpa_type == RING) {
                const bool kv_chunk_is_joint = k_chunk >= num_local_k_chunks;
                // Global index into the padded KV tensor. Chunked: non-monotonic local→abs map.
                if constexpr (chunked_enabled) {
                    kv_global_start_tile =
                        kv_global_tile_for_local<true, 0, chunked_chunk_size_t, chunked_q_local_padded_Nt>(
                            ring_id, k_chunk * Sk_chunk_t);
                } else {
                    kv_global_start_tile = local_padded_Nt * ring_id + k_chunk * Sk_chunk_t;
                }
                if (!kv_chunk_is_joint && (kv_global_start_tile >= logical_nt)) {
                    // This is a KV chunk on spatial input beyond the logical N, and not joint KV. Skip it.
                    continue;
                }
            }

            KV_chunks_processed_in_iter++;

            // Chunked-prefill: never take this skip (local-frame causal_k_limit doesn't apply —
            // the diag stamp uses absolute coords every k_chunk instead).
            if (sdpa_type == RING && !chunked_enabled && k_chunk >= causal_k_limit && is_causal) {
                dfb_k_in_obj.wait_front(k_chunk_tiles);
                dfb_v_in_obj.wait_front(v_chunk_tiles);
                // these bare wait_front->pop_front drains (this K/V chunk is skipped, no
                // matmul consumes it) would trap the Quasar unpacker (POP_TILES races past WAIT_TILES).
                // dummy_unpack() orders each POP after its WAIT via an UNPACR_NOP; reads nothing, no-op on WH/BH.
                dummy_unpack(dfb_k_in);
                dummy_unpack(dfb_v_in);
                dfb_k_in_obj.pop_front(k_chunk_tiles);
                dfb_v_in_obj.pop_front(v_chunk_tiles);

                continue;
            }

            /**
             * QK = Q_CHUNK @ K_CHUNK
             *
             * matmul_blocks internally waits on both inputs
             */
            // QK = Q @ K^T via the matmul's native SrcA transpose (transpose=true), reading dfb_k_in
            // directly. The srca-transpose LLK on the rebased base provides the SrcA transpose the Quasar
            // matmul unpacker was missing, so the transpose-free kt-staging workaround is gone (WH always
            // had SrcA transpose). matmul_blocks packs via pack_tile naming dfb_qk_im but does not itself
            // reconfig the packer, so re-point it here first.
            reconfig_data_format(dfb_k_in, dfb_q_in);
            pack_reconfig_out(dfb_qk_im);
            matmul_blocks(
                dfb_q_in_obj,
                dfb_k_in_obj,
                dfb_qk_im_obj,
                Sq_chunk_t,
                Sk_chunk_t,
                DHt,
                qk_num_blocks,
                qk_in0_num_subblocks,
                qk_in1_num_subblocks,
                qk_in0_block_w,
                qk_subblock_h,
                qk_subblock_w,
                true /*transpose*/);

            /**
             * Note
             * Typically, scores is multiplied by a scalar here. We employed an optimization
             * where we fuse the scaling into exp both in exp(x - max) and exp(prev_max - cur_max).
             * This gives us scaling for free on the performance-critical exp(x - max) computation.
             */

            bool apply_mask = false;
            bool needs_padding_mask =
                (sdpa_type == RING) &&
                ((ring_iter_needs_global_n_mask && k_chunk == global_n_mask_chunk_id) ||
                 (local_n_needs_masking && k_chunk == local_n_mask_chunk_id) ||
                 (ring_iter_needs_joint_n_mask && (k_chunk - num_local_k_chunks) == joint_n_mask_chunk_id) ||
                 (lw_mask.straddle_num_padded_tiles > 0 && k_chunk == lw_mask.straddle_mask_chunk_id));
            if (sdpa_type == RING && !is_causal) {
                apply_mask = needs_padding_mask;
            } else if (is_causal || sliding_window_size > 0) {
                // Chunked-prefill (RING): use abs K so the causal-overlap test matches the diag stamp's frame.
                uint32_t k_low_idx;
                uint32_t k_high_idx;
                if constexpr (sdpa_type == RING && chunked_enabled) {
                    k_low_idx = kv_global_start_tile;
                    k_high_idx = k_low_idx + Sk_chunk_t;
                    // Straddle: chunk crosses a per-chunk slab boundary in the local cache. The
                    // tail tiles land in the next slab, so the actual high global K is shifted by
                    // chunk_size_t - q_local_padded_Nt.
                    if (chunked_q_local_padded_Nt > 0) {
                        const uint32_t local_start = k_chunk * Sk_chunk_t;
                        const uint32_t slab_end_local =
                            (local_start / chunked_q_local_padded_Nt + 1) * chunked_q_local_padded_Nt;
                        if (local_start + Sk_chunk_t > slab_end_local) {
                            k_high_idx += (chunked_chunk_size_t - chunked_q_local_padded_Nt);
                        }
                    }
                } else {
                    k_low_idx = k_chunk * Sk_chunk_t;
                    k_high_idx = k_low_idx + Sk_chunk_t;
                }
                // Apply mask if causal overlap, sliding window, or this K chunk has padding
                apply_mask = (q_start_tile < k_high_idx) || (sliding_window_size > 0) || needs_padding_mask;
            } else if constexpr (use_provided_mask) {
                apply_mask = true;
            } else if constexpr (use_padded_mask) {
                // Apply mask only on the last K chunk
                apply_mask = (k_chunk == iter_k_chunk_end - 1);
            } else if constexpr (use_joint_mask) {
                // Apply mask for specific chunk combinations
                apply_mask = (k_chunk == mask_chunk_0) || (k_chunk == mask_chunk_1);
            }

            if (apply_mask) {
                /* QK += MASK */
                reconfig_data_format(dfb_qk_im, dfb_mask_in);
                if constexpr (lightweight_mask_enabled) {
                    // Re-enter reserved state on dfb_qk_im so the lightweight mask can be stamped in-place.
                    // matmul_blocks above already pushed the QK tiles, so tiles_received has been bumped;
                    // without the pop+push cycle below, reduce_c's wait-front would return immediately
                    // and unpack could start before the mask stamps land in L1.
                    // Safe because pop-front only moves rd_ptr (L1 data is untouched), and on a
                    // single-buffered DFB of size qk_chunk_tiles the re-reserved wr_ptr wraps back to the
                    // same physical region holding the QK scores.
                    // Warning: this won't work if dfb_qk_im is double-buffered -- the stamps would land
                    // in the other buffer, leaving the QK scores unmasked.
                    dfb_qk_im_obj.wait_front(Sk_chunk_t * Sq_chunk_t);
                    // bare wait_front->pop_front (the pop/re-reserve cycle only moves the
                    // rd/wr ptr, no op consumes the QK tiles) would trap the Quasar unpacker. dummy_unpack()
                    // orders POP after WAIT via an UNPACR_NOP; reads nothing, no-op on WH/BH.
                    dummy_unpack(dfb_qk_im);
                    dfb_qk_im_obj.pop_front(Sk_chunk_t * Sq_chunk_t);
                    dfb_qk_im_obj.reserve_back(Sk_chunk_t * Sq_chunk_t);
                    // Chunked-prefill: feed abs K (matches abs q_start_tile so diag stamp lines up).
                    uint32_t k_start_tile_for_mask;
                    uint32_t lw_straddle_col = 0;
                    uint32_t lw_straddle_jump = 0;
                    if constexpr (sdpa_type == RING && chunked_enabled) {
                        k_start_tile_for_mask = kv_global_start_tile;
                        // Chunked-prefill straddle: a K-chunk can begin in one per-chunk K
                        // region and end in the next when k_chunk_size does not divide
                        // q_local_padded_Nt. Global K is non-contiguous across the K-chunk in
                        // that case (jumps by chunk_size_t - q_local_padded_Nt between regions),
                        // so we signal the column boundary (straddle_col) and the jump
                        // (straddle_jump) to the diag stamp — see same comment block in
                        // compute_streaming.hpp:sdpa_inner_loop_step for the full picture.
                        if (chunked_q_local_padded_Nt > 0) {
                            const uint32_t local_start = k_chunk * Sk_chunk_t;
                            const uint32_t slab_end_local =
                                (local_start / chunked_q_local_padded_Nt + 1) * chunked_q_local_padded_Nt;
                            if (local_start + Sk_chunk_t > slab_end_local) {
                                lw_straddle_col = slab_end_local - local_start;
                                lw_straddle_jump = chunked_chunk_size_t - chunked_q_local_padded_Nt;
                            }
                        }
                    } else {
                        k_start_tile_for_mask = k_chunk * Sk_chunk_t;
                    }
                    lw_mask.template apply<dst_size>(
                        dfb_mask_in,
                        dfb_qk_im,
                        Sk_chunk_t,
                        Sq_chunk_t,
                        k_chunk,
                        num_local_k_chunks,
                        ring_iter_needs_global_n_mask,
                        ring_iter_needs_joint_n_mask,
                        local_n_needs_masking,
                        global_n_mask_chunk_id,
                        local_n_mask_chunk_id,
                        joint_n_mask_chunk_id,
                        q_start_tile,
                        k_start_tile_for_mask,
                        lw_straddle_col,
                        lw_straddle_jump);
                    // pack-side drain (guarded path: the mask apply above can be a no-op, leaving
                    // reserve_back->push_back bare).
                    dummy_pack(dfb_qk_im);
                    dfb_qk_im_obj.push_back(Sk_chunk_t * Sq_chunk_t);
                } else {
                    add_block_inplace(dfb_qk_im_obj, dfb_mask_in_obj, qk_chunk_tiles);
                }
            }

            /**
             * reduce_c can perform both reduce_max and eltwise max with previous result.
             * if do_eltwise_max:
             *  cur_max = eltwise_max(prev_max, max(qk, dim=-1))
             * else:
             *  cur_max = max(qk, dim=-1)
             *
             * Use the reduce_c overload with cols as a runtime arg which uses standard
             * reduce_tile + binary_max_tile. The overload with cols as a template arg
             * is bf16-only but dfb_qk_im could be fp32.
             */
            reconfig_data_format(dfb_qk_im, dfb_identity_scale_in);
            reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, dfb_qk_im, dfb_identity_scale_in, Sq_chunk_t>(
                dfb_qk_im_obj,
                dfb_identity_scale_in_obj,
                *alias_cur_max,
                *alias_prev_max,
                Sk_chunk_t,
                processed_k_chunks > 0);

            /**
             * sub_exp fuses a few operations.
             * In-place it performs `QK = exp((QK - cur_max) * scale)`
             *
             * It also partially performs reduce_sum on the output using L1 accumulation.
             * `cur_sum = sum_tiles(exp((QK - cur_max) * scale), dim=-1)`
             *
             * Partial reduce_sum is used to push the final row_reduction within a tile
             * outside of the loop over K chunks.
             */
            const bool rescale_running = merged_sum && processed_k_chunks > 0;
            if constexpr (merged_sum) {
                if (rescale_running) {
                    reconfig_data_format(alias_prev_max->get_id(), alias_cur_max->get_id());
                    pack_reconfig_out(dfb_exp_max_diff);
                    sub_exp_block<scale_fp32>(*alias_prev_max, *alias_cur_max, dfb_exp_max_diff_obj, Sq_chunk_t);
                    alias_prev_max->pop_front(Sq_chunk_t);
                    rescale_sum_into_reserved(*alias_prev_sum, dfb_exp_max_diff_obj, Sq_chunk_t);
                }
            }
            sub_exp_block_bcast_cols_inplace<dfb_qk_im, Sq_chunk_t, scale_fp32, true>(
                dfb_qk_im_obj, *alias_cur_max, *alias_cur_sum, Sk_chunk_t, rescale_running);
            if (rescale_running) {
                alias_prev_sum->pop_front(Sq_chunk_t);
            }

            if constexpr (merged_sum) {
#ifdef ARCH_QUASAR
                const bool rescale_in_dst = rescale_running;
#else
                // WH/BH: a second matmul_block_init call site keeps the unpack MOP config from inlining with
                // constant dims (ttreplay immediates), so prev is rescaled in separate passes after P@V.
                constexpr bool rescale_in_dst = false;
#endif
                if (rescale_in_dst) {
                    alias_mm2_prev_out->wait_front(out_chunk_tiles);
                    dfb_exp_max_diff_obj.wait_front(Sq_chunk_t);
                }
                reconfig_data_format(dfb_v_in, dfb_qk_im);
                pack_reconfig_out(alias_mm2_cur_out->get_id());
                DataflowBufferAnyPattern* no_dfb = nullptr;
                matmul_blocks(
                    dfb_qk_im_obj,
                    dfb_v_in_obj,
                    *alias_mm2_cur_out,
                    Sq_chunk_t,
                    vDHt,
                    Sk_chunk_t,
                    out_num_blocks,
                    out_in0_num_subblocks,
                    out_in1_num_subblocks,
                    out_in0_block_w,
                    out_subblock_h,
                    out_subblock_w,
                    false /*transpose*/,
                    false /*add_mask*/,
                    no_dfb,
                    no_dfb,
                    rescale_in_dst,
                    alias_mm2_prev_out,
                    &dfb_exp_max_diff_obj);
                if (rescale_in_dst) {
                    alias_mm2_prev_out->pop_front(out_chunk_tiles);
                    dfb_exp_max_diff_obj.pop_front(Sq_chunk_t);
                }
                dfb_qk_im_obj.pop_front(qk_chunk_tiles);
#ifndef ARCH_QUASAR
                if (rescale_running) {
                    mul_block_bcast_cols<Sq_chunk_t, vDHt, true /*immediate_pop*/, false /*pack_accumulate*/>(
                        *alias_mm2_prev_out, dfb_exp_max_diff_obj, *alias_mm2_prev_out);
                    add_block_inplace<true>(*alias_mm2_cur_out, *alias_mm2_prev_out, out_chunk_tiles);
                }
#endif
            } else {
                // Reconfigure unpackers: srcA (context 0) = dfb_v_in, srcB (context 1) = dfb_qk_im (operands are
                // swapped in matmul)
                reconfig_data_format(dfb_v_in, dfb_qk_im);
                pack_reconfig_out(alias_mm2_cur_out->get_id());

                /* OUT_IM = QK @ V_CHUNK */
                matmul_blocks(
                    dfb_qk_im_obj,
                    dfb_v_in_obj,
                    *alias_mm2_cur_out,
                    Sq_chunk_t,
                    vDHt,
                    Sk_chunk_t,
                    out_num_blocks,
                    out_in0_num_subblocks,
                    out_in1_num_subblocks,
                    out_in0_block_w,
                    out_subblock_h,
                    out_subblock_w,
                    false /*transpose*/);

                dfb_qk_im_obj.pop_front(qk_chunk_tiles);
                reconfig_data_format(alias_prev_max->get_id(), alias_cur_max->get_id());

                /* OUT_ACC += OUT_IM */
                if (processed_k_chunks > 0) {
                    /**
                     * dfb_exp_max_diff = torch.exp((dfb_prev_max - dfb_cur_max) * scale)
                     * Scale is fused into exp again since max is the max of unscaled scores.
                     */
                    // sub_exp_block packs its EMD result via a bare pack_tile (no internal pack_reconfig_out),
                    // so the caller must select the pack output operand first. On Quasar the packer is
                    // sticky-dest: without this it stays latched to the previous op's output (the QK@V matmul)
                    // and EMD would be written to that ring instead of dfb_exp_max_diff. (The
                    // reconfig_data_format above only sets the UNPACKers.)
                    pack_reconfig_out(dfb_exp_max_diff);
                    sub_exp_block<scale_fp32>(*alias_prev_max, *alias_cur_max, dfb_exp_max_diff_obj, Sq_chunk_t);
                    alias_prev_max->pop_front(Sq_chunk_t);

                    /**
                     * dfb_cur_sum = dfb_cur_sum + dfb_prev_sum * dfb_exp_max_diff
                     * bcast_cols since max_diff is a column vector and prev_sum is a partial reduction
                     * (the sum of tiles in dim=-1 of QK), still full tiles here.
                     */
                    mul_tiles_bcast_cols_inplace(*alias_prev_sum, dfb_exp_max_diff_obj, Sq_chunk_t);
                    add_block_inplace(*alias_cur_sum, *alias_prev_sum, Sq_chunk_t);

                    /**
                     * alias_mm2_cur_out += alias_mm2_prev_out * dfb_exp_max_diff, as two non-accumulating
                     * ops (the proven sdpa_decode flash form): scale prev in place, then add it into cur.
                     * Do NOT use the fused pack_accumulate=true form here: it L1-accumulates onto the
                     * already-pushed QK@V tiles in alias_mm2_cur_out WITHOUT a reserve_back, relying on the
                     * packer dest landing on those tiles — which the Quasar sticky-dest packer (pack_init
                     * re-latches L1_Dest_addr; WR-relative, no-wrap addressing) mis-targets → the prev-chunk
                     * contribution is lost and compounds per chunk (multi-chunk PCC ~0.03). WH is unaffected
                     * but this two-op form is arch-agnostic and validated on both.
                     */
                    mul_block_bcast_cols<Sq_chunk_t, vDHt, true /*immediate_pop*/, false /*pack_accumulate*/>(
                        *alias_mm2_prev_out, dfb_exp_max_diff_obj, *alias_mm2_prev_out);
                    add_block_inplace<true>(*alias_mm2_cur_out, *alias_mm2_prev_out, out_chunk_tiles);
                }
            }

            // Swap DFB handles to prepare for next iteration.
            std::swap(alias_mm2_prev_out, alias_mm2_cur_out);
            std::swap(alias_prev_max, alias_cur_max);
            if constexpr (!merged_sum) {
                // Separate sum DFBs: swap the ping-pong halves. Merged: the running sum is already the front
                // block of the single dfb_sum_A, so there is no swap.
                std::swap(alias_prev_sum, alias_cur_sum);
            }

            processed_k_chunks++;
        }

        /**
         * Performs final row-reduction on the partial sum.
         */
        matmul_reduce<Sq_chunk_t>(dfb_col_identity_obj, *alias_prev_sum);

        /**
         * Process attention sink as a virtual K chunk.
         * The attention sink provides additional logits that are included in the softmax
         * denominator but don't contribute to the output (no S @ V computation).
         * This effectively allows some attention probability to be "absorbed" by the sink,
         * reducing attention weights on actual tokens.
         *
         * Shape of attention_sink: [Sq_chunk_t, 1] tiles
         * Each head has one sink logit value that is broadcast to all query positions in the chunk.
         * The reader kernel replicates the per-head value across all Sq_chunk_t positions.
         *
         * NOTE (Quasar): the sink path keeps separate 1-tile sum_A/sum_B DFBs (no merged sum), so
         * in-place helpers on them must reserve_back before packing (see matmul_reduce). Covered by
         * tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_sdpa_attention_sink.py.
         */
        if constexpr (use_attention_sink) {
            // Treat attention_sink as scores (already scaled)
            // Shape: [Sq_chunk_t, 1] tiles - same per-head sink value broadcast to all query positions

            // 1. Update running max: cur_max = max(prev_max, attention_sink)
            //    This compares the previous max with the sink logit
            reconfig_data_format(dfb_attention_sink, dfb_identity_scale_in);

            // Runtime-cols reduce_c (as in the flash loop above): the compile-time-cols overload copies
            // prev_max with a within-face-only transpose, which Quasar's unpack-A init rejects.
            reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, dfb_attention_sink, dfb_identity_scale_in, Sq_chunk_t>(
                dfb_attention_sink_obj, dfb_identity_scale_in_obj, *alias_cur_max, *alias_prev_max, 1, true);

            // 2. Compute exp((prev_max - cur_max) * scale) to rescale previous statistics
            //    sub_exp_block packs via a bare pack_tile; on Quasar the packer is still latched to
            //    alias_cur_max from the reduce above, so point it at dfb_exp_max_diff first.
            pack_reconfig_out(dfb_exp_max_diff);
            sub_exp_block<scale_fp32>(*alias_prev_max, *alias_cur_max, dfb_exp_max_diff_obj, Sq_chunk_t);
            alias_prev_max->pop_front(Sq_chunk_t);

            // 3. Rescale previous sum: prev_sum *= exp(prev_max - cur_max)
            mul_tiles_bcast_cols_inplace(*alias_prev_sum, dfb_exp_max_diff_obj, Sq_chunk_t);
            // 4. Compute exp((attention_sink - cur_max) * scale) and accumulate in cur_sum
            //    This adds the attention sink's contribution to the softmax denominator
            sub_exp_block_bcast_cols_inplace<dfb_attention_sink, Sq_chunk_t, scale_fp32, false>(
                dfb_attention_sink_obj, *alias_cur_max, *alias_cur_sum, 1);

            // 5. Add rescaled previous sum to current sum: cur_sum += prev_sum
            add_block_inplace(*alias_cur_sum, *alias_prev_sum, Sq_chunk_t);

            // 6. Update running statistics for final normalization
            std::swap(alias_prev_sum, alias_cur_sum);
            std::swap(alias_prev_max, alias_cur_max);

            // 7. Rescale accumulated output: mm2_prev_out *= exp(prev_max - cur_max)
            //    Note: We do NOT compute attention_sink @ V, so output only has real token contributions
            //    But we need to rescale it due to the updated max
            mul_block_bcast_cols<Sq_chunk_t, vDHt, false, false>(
                *alias_mm2_prev_out, dfb_exp_max_diff_obj, *alias_mm2_cur_out);
            std::swap(alias_mm2_prev_out, alias_mm2_cur_out);
        }

        if constexpr (sdpa_type == RING) {
            log_block(*alias_prev_sum, *alias_cur_max, Sq_chunk_t);

            // Scale prev_max by scale_fp32
            mul_block_bcast_scalar_inplace<dfb_scale_in, Sq_chunk_t>(*alias_prev_max, dfb_scale_in_obj);
            add_block_inplace(*alias_prev_max, *alias_cur_max, Sq_chunk_t);

            /* dfb_cur_sum = 1.0 / dfb_cur_sum */
            recip_block_inplace(*alias_prev_sum, Sq_chunk_t);
            /* dfb_out_accumulate_im *= dfb_cur_sum */
            mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(*alias_mm2_prev_out, *alias_prev_sum);

            if (ring_iter > 0) {
                // Update output according to previous and current LSE
                /**
                 * sig = torch.sigmoid(cur_lse - prev_lse)
                 * out = prev_out - sig * (prev_out - cur_out)
                 * lse = prev_lse - torch.logsigmoid(prev_lse - cur_lse)
                 */
                dfb_lse_in_obj.wait_front(Sq_chunk_t);
                dfb_prev_out_obj.wait_front(out_chunk_tiles);

                auto& alias_cur_lse = *alias_prev_max;      // full
                auto& alias_sig = *alias_cur_max;           // empty
                auto& alias_cur_out = *alias_mm2_prev_out;  // full
                auto& alias_sub = *alias_mm2_cur_out;       // empty
                const uint32_t dfb_lse_in = dfb_lse_in_obj.get_id();
                const uint32_t dfb_prev_out = dfb_prev_out_obj.get_id();

                // alias_sig = sigmoid(alias_cur_lse - dfb_lse_in)
                sigmoid_sub(alias_cur_lse, dfb_lse_in_obj, alias_sig, Sq_chunk_t);

                // alias_sub = dfb_prev_out - alias_cur_out
                reconfig_data_format(dfb_prev_out, alias_cur_out.get_id());
                sub_block(dfb_prev_out_obj, alias_cur_out, alias_sub, out_chunk_tiles);
                // alias_sub *= alias_sig
                reconfig_data_format(alias_sub.get_id(), alias_sig.get_id());
                mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(alias_sub, alias_sig);
                // dfb_out = dfb_prev_out - alias_sub
                reconfig_data_format(dfb_prev_out, alias_sub.get_id());
                pack_reconfig_out(dfb_out_obj.get_id());
                sub_block(dfb_prev_out_obj, alias_sub, dfb_out_obj, out_chunk_tiles);
                dfb_prev_out_obj.pop_front(out_chunk_tiles);
                alias_cur_out.pop_front(out_chunk_tiles);
                alias_sub.pop_front(out_chunk_tiles);

                // alias_sig = sigmoid(dfb_lse_in - alias_cur_lse)
                // alias_cur_lse = log(alias_sig)
                // dfb_lse_out = dfb_lse_in - alias_cur_lse
                pack_reconfig_out(alias_sig.get_id());
                reconfig_data_format(dfb_lse_in, alias_cur_lse.get_id());
                logsigmoid_sub(dfb_lse_in_obj, alias_cur_lse, alias_sig, Sq_chunk_t);
                sub_block(dfb_lse_in_obj, alias_sig, dfb_lse_out_obj, Sq_chunk_t);
                alias_sig.pop_front(Sq_chunk_t);
                alias_cur_lse.pop_front(Sq_chunk_t);
                dfb_lse_in_obj.pop_front(Sq_chunk_t);
            } else {
                pack_reconfig_out(dfb_out_obj.get_id());
                copy_block(*alias_mm2_prev_out, dfb_out_obj, out_chunk_tiles);

                pack_reconfig_out(dfb_lse_out_obj.get_id());
                copy_block(*alias_prev_max, dfb_lse_out_obj, Sq_chunk_t);
            }
        } else {
            /* dfb_cur_sum = 1.0 / dfb_cur_sum */
            recip_block_inplace(*alias_prev_sum, Sq_chunk_t);

            /* dfb_out_accumulate_im *= dfb_cur_sum */
            pack_reconfig_out(dfb_out_obj.get_id());
            mul_block_bcast_cols<Sq_chunk_t, vDHt, false, false>(*alias_mm2_prev_out, *alias_prev_sum, dfb_out_obj);

            // free up dfb_prev_max after K chunks
            alias_prev_max->pop_front(Sq_chunk_t);
        }

        // When q_per_core == 1, Q is identical across ring iterations so we keep it
        // fronted in the DFB and only pop on the last iteration to avoid redundant DRAM re-reads.
        if (q_per_core > 1 || is_last_ring_iter) {
            dfb_q_in_obj.pop_front(q_chunk_tiles);
        }

        // Under global Q scheduling the reader pushes one dfb_attention_sink slot per Q iter,
        // so we must drain matching slots inside this loop. Pre-PR the push/pop pair was
        // 1:1 outside the loop; the new cadence is 1:1 per iter.
        if constexpr (use_attention_sink) {
            dfb_attention_sink_obj.pop_front(Sq_chunk_t);
        }
    }

    if constexpr (sdpa_type == RING) {
        if (KV_chunks_processed_in_iter % 2 == 0) {
            dfb_k_in_obj.wait_front(k_chunk_tiles);
            dfb_v_in_obj.wait_front(v_chunk_tiles);
            // bare wait_front->pop_front drains (nothing consumes these K/V tiles) would
            // trap the Quasar unpacker. dummy_unpack() orders each POP after its WAIT via an UNPACR_NOP.
            dummy_unpack(dfb_k_in);
            dummy_unpack(dfb_v_in);
            dfb_k_in_obj.pop_front(k_chunk_tiles);
            dfb_v_in_obj.pop_front(v_chunk_tiles);
        }
    }
}

/******************************************************************************
 *                          SDPA WRAPPER FUNCTIONS                            *
 ******************************************************************************/

/**
 * Standard SDPA with optional causal masking, attention sink, and sliding window.
 */
template <
    uint32_t dfb_qk_im,
    uint32_t dfb_identity_scale_in,
    uint32_t dfb_attention_sink,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    uint32_t vDHt,
    bool use_attention_sink,
    bool is_causal,
    bool use_provided_mask,
    bool use_padded_mask,
    bool is_chunked,
    uint32_t scale_fp32,
    uint32_t sliding_window_size,
    bool lightweight_mask_enabled = false,
    bool use_windowed_narrowing = false,
    uint32_t dfb_windowed_k_range = 0,
    typename QInDFB,
    typename KInDFB,
    typename VInDFB,
    typename MaskInDFB,
    typename ColIdentityDFB,
    typename OutImADFB,
    typename OutImBDFB,
    typename MaxADFB,
    typename MaxBDFB,
    typename SumADFB,
    typename SumBDFB,
    typename ExpMaxDiffDFB,
    typename OutDFB,
    typename QkImDFB,
    typename IdentityScaleInDFB,
    typename AttentionSinkDFB,
    typename WindowedKRangeDFB>
void sdpa_standard(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t qk_num_blocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t out_num_blocks,
    const uint32_t iter_q_start,
    const uint32_t iter_q_end,
    const uint32_t q_num_chunks,
    const uint32_t local_q_start,
    const uint32_t chunked_q_chunk_offset,
    const uint32_t k_num_chunks,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t v_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    QInDFB& dfb_q_in,
    KInDFB& dfb_k_in,
    VInDFB& dfb_v_in,
    MaskInDFB& dfb_mask_in,
    ColIdentityDFB& dfb_col_identity,
    OutImADFB& dfb_out_im_A,
    OutImBDFB& dfb_out_im_B,
    MaxADFB& dfb_max_A,
    MaxBDFB& dfb_max_B,
    SumADFB& dfb_sum_A,
    SumBDFB& dfb_sum_B,
    ExpMaxDiffDFB& dfb_exp_max_diff,
    OutDFB& dfb_out,
    QkImDFB& dfb_qk_im_obj,
    IdentityScaleInDFB& dfb_identity_scale_in_obj,
    AttentionSinkDFB& dfb_attention_sink_obj,
    WindowedKRangeDFB& dfb_windowed_k_range_obj,
    const LightweightMaskContext& lw_mask = {},
    const bool use_zigzag_balancing = false) {
    sdpa_inner_loop<
        STANDARD,
        dfb_qk_im,
        dfb_identity_scale_in,
        dfb_attention_sink,
        0,  // dfb_scale_in (not used)
        Sq_chunk_t,
        Sk_chunk_t,
        0,  // NH (not used)
        DHt,
        vDHt,
        use_attention_sink,
        use_provided_mask,
        use_padded_mask,
        false,  // use_joint_mask (not used)
        is_chunked,
        scale_fp32,
        sliding_window_size,
        lightweight_mask_enabled,
        false,  // chunked_enabled (not used)
        0,      // chunked_q_local_padded_Nt (not used)
        0,      // chunked_chunk_size_t (not used)
        use_windowed_narrowing,
        dfb_windowed_k_range>(
        Skt,
        qk_in0_block_w,
        qk_subblock_w,
        qk_subblock_h,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        qk_num_blocks,
        out_in0_block_w,
        out_subblock_w,
        out_subblock_h,
        out_in0_num_subblocks,
        out_in1_num_subblocks,
        out_num_blocks,
        iter_q_start,
        iter_q_end,
        q_num_chunks,
        local_q_start,
        chunked_q_chunk_offset,
        0,             // iter_k_chunk_start
        k_num_chunks,  // iter_k_chunk_end
        q_chunk_tiles,
        k_chunk_tiles,
        v_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        0,      // mask_chunk_0 (not used)
        0,      // mask_chunk_1 (not used)
        0,      // ring_iter (not used)
        0,      // ring_id (not used)
        0,      // num_local_k_chunks (not used)
        0,      // local_padded_Nt (not used)
        0,      // logical_nt (not used)
        false,  // ring_iter_needs_global_n_mask (not used)
        false,  // ring_iter_needs_joint_n_mask (not used)
        false,  // local_n_needs_masking (not used)
        0,      // global_n_mask_chunk_id (not used)
        0,      // local_n_mask_chunk_id (not used)
        0,      // joint_n_mask_chunk_id (not used)
        dfb_q_in,
        dfb_k_in,
        dfb_v_in,
        dfb_mask_in,
        dfb_col_identity,
        dfb_out_im_A,
        dfb_out_im_B,
        dfb_max_A,
        dfb_max_B,
        dfb_sum_A,
        dfb_sum_B,
        dfb_exp_max_diff,
        dfb_q_in,  // dfb_lse_in (not used)
        dfb_q_in,  // dfb_lse_out (not used)
        dfb_q_in,  // dfb_prev_out (not used)
        dfb_out,
        dfb_qk_im_obj,
        dfb_identity_scale_in_obj,
        dfb_attention_sink_obj,
        dfb_q_in,  // dfb_scale_in (not used)
        dfb_windowed_k_range_obj,
        lw_mask,
        is_causal,
        false,  // is_balanced (not used)
        use_zigzag_balancing);
}

/**
 * Joint SDPA for multi-modal attention.
 */
template <
    uint32_t dfb_qk_im,
    uint32_t dfb_identity_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    bool use_joint_mask,
    uint32_t scale_fp32,
    typename QInDFB,
    typename KInDFB,
    typename VInDFB,
    typename MaskInDFB,
    typename ColIdentityDFB,
    typename OutImADFB,
    typename OutImBDFB,
    typename MaxADFB,
    typename MaxBDFB,
    typename SumADFB,
    typename SumBDFB,
    typename ExpMaxDiffDFB,
    typename OutDFB,
    typename QkImDFB,
    typename IdentityScaleInDFB>
void sdpa_joint(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t qk_num_blocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t out_num_blocks,
    const uint32_t local_q_start,
    const uint32_t local_q_end,
    const uint32_t k_num_chunks,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t mask_chunk_0,
    const uint32_t mask_chunk_1,
    QInDFB& dfb_q_in,
    KInDFB& dfb_k_in,
    VInDFB& dfb_v_in,
    MaskInDFB& dfb_mask_in,
    ColIdentityDFB& dfb_col_identity,
    OutImADFB& dfb_out_im_A,
    OutImBDFB& dfb_out_im_B,
    MaxADFB& dfb_max_A,
    MaxBDFB& dfb_max_B,
    SumADFB& dfb_sum_A,
    SumBDFB& dfb_sum_B,
    ExpMaxDiffDFB& dfb_exp_max_diff,
    OutDFB& dfb_out,
    QkImDFB& dfb_qk_im_obj,
    IdentityScaleInDFB& dfb_identity_scale_in_obj) {
    ASSERT(dfb_qk_im_obj.get_id() == dfb_qk_im);
    ASSERT(dfb_identity_scale_in_obj.get_id() == dfb_identity_scale_in);
    sdpa_inner_loop<
        JOINT,
        dfb_qk_im,
        dfb_identity_scale_in,
        0,  // dfb_attention_sink (not used)
        0,  // dfb_scale_in (not used)
        Sq_chunk_t,
        Sk_chunk_t,
        0,  // NH (not used)
        DHt,
        DHt,    // vDHt = DHt
        false,  // use_attention_sink (not used)
        false,  // use_provided_mask (not used)
        false,  // use_padded_mask (not used)
        use_joint_mask,
        false,  // is_chunked (not used)
        scale_fp32,
        0>(  // sliding_window_size (not used)
        Skt,
        qk_in0_block_w,
        qk_subblock_w,
        qk_subblock_h,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        qk_num_blocks,
        out_in0_block_w,
        out_subblock_w,
        out_subblock_h,
        out_in0_num_subblocks,
        out_in1_num_subblocks,
        out_num_blocks,
        local_q_start,  // iter_q_start
        local_q_end,    // iter_q_end
        0,              // q_num_chunks (not used)
        local_q_start,
        0,             // chunked_q_chunk_offset (not used)
        0,             // iter_k_chunk_start
        k_num_chunks,  // iter_k_chunk_end
        q_chunk_tiles,
        k_chunk_tiles,
        k_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        mask_chunk_0,
        mask_chunk_1,
        0,      // ring_iter (not used)
        0,      // ring_id (not used)
        0,      // num_local_k_chunks (not used)
        0,      // local_padded_Nt (not used)
        0,      // logical_nt (not used)
        false,  // ring_iter_needs_global_n_mask (not used)
        false,  // ring_iter_needs_joint_n_mask (not used)
        false,  // local_n_needs_masking (not used)
        0,      // global_n_mask_chunk_id (not used)
        0,      // local_n_mask_chunk_id (not used)
        0,      // joint_n_mask_chunk_id (not used)
        dfb_q_in,
        dfb_k_in,
        dfb_v_in,
        dfb_mask_in,
        dfb_col_identity,
        dfb_out_im_A,
        dfb_out_im_B,
        dfb_max_A,
        dfb_max_B,
        dfb_sum_A,
        dfb_sum_B,
        dfb_exp_max_diff,
        dfb_q_in,  // dfb_lse_in (not used)
        dfb_q_in,  // dfb_lse_out (not used)
        dfb_q_in,  // dfb_prev_out (not used)
        dfb_out,
        dfb_qk_im_obj,
        dfb_identity_scale_in_obj,
        dfb_q_in,   // dfb_attention_sink (not used)
        dfb_q_in,   // dfb_scale_in (not used)
        dfb_q_in);  // dfb_windowed_k_range (not used)
}

/**
 * Ring SDPA for distributed multi-device attention.
 */
template <
    uint32_t dfb_qk_im,
    uint32_t dfb_identity_scale_in,
    uint32_t dfb_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t NH,
    uint32_t DHt,
    uint32_t vDHt,
    uint32_t scale_fp32,
    bool lightweight_mask_enabled = false,
    bool chunked_enabled = false,
    uint32_t chunked_q_local_padded_Nt = 0,
    uint32_t chunked_chunk_size_t = 0,
    typename QInDFB,
    typename KInDFB,
    typename VInDFB,
    typename MaskInDFB,
    typename ColIdentityDFB,
    typename OutImADFB,
    typename OutImBDFB,
    typename MaxADFB,
    typename MaxBDFB,
    typename SumADFB,
    typename SumBDFB,
    typename ExpMaxDiffDFB,
    typename LseInDFB,
    typename LseOutDFB,
    typename PrevOutDFB,
    typename OutDFB,
    typename QkImDFB,
    typename IdentityScaleInDFB,
    typename ScaleInDFB>
void sdpa_ring(
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t qk_num_blocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t out_num_blocks,
    const uint32_t global_q_start,
    const uint32_t global_q_end,
    const uint32_t q_num_chunks,
    const uint32_t iter_k_chunk_start,
    const uint32_t iter_k_chunk_end,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t v_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t ring_iter,
    const uint32_t ring_id,
    const uint32_t num_local_k_chunks,
    const uint32_t local_padded_Nt,
    const uint32_t logical_nt,
    const bool ring_iter_needs_global_n_mask,
    const bool ring_iter_needs_joint_n_mask,
    const bool local_n_needs_masking,
    const uint32_t global_n_mask_chunk_id,
    const uint32_t local_n_mask_chunk_id,
    const uint32_t joint_n_mask_chunk_id,
    QInDFB& dfb_q_in,
    KInDFB& dfb_k_in,
    VInDFB& dfb_v_in,
    MaskInDFB& dfb_mask_in,
    ColIdentityDFB& dfb_col_identity,
    OutImADFB& dfb_out_im_A,
    OutImBDFB& dfb_out_im_B,
    MaxADFB& dfb_max_A,
    MaxBDFB& dfb_max_B,
    SumADFB& dfb_sum_A,
    SumBDFB& dfb_sum_B,
    ExpMaxDiffDFB& dfb_exp_max_diff,
    LseInDFB& dfb_lse_in,
    LseOutDFB& dfb_lse_out,
    PrevOutDFB& dfb_prev_out,
    OutDFB& dfb_out,
    QkImDFB& dfb_qk_im_obj,
    IdentityScaleInDFB& dfb_identity_scale_in_obj,
    ScaleInDFB& dfb_scale_in_obj,
    const LightweightMaskContext& lw_mask,
    const bool is_causal_ring_iter,
    const bool skip_first_half_q,
    const bool is_last_ring_iter,
    const bool use_zigzag_balancing = false,
    const ChunkedContext& chunked = {}) {
    sdpa_inner_loop<
        RING,
        dfb_qk_im,
        dfb_identity_scale_in,
        0,  // dfb_attention_sink (not used)
        dfb_scale_in,
        Sq_chunk_t,
        Sk_chunk_t,
        NH,
        DHt,
        vDHt,
        false,  // use_attention_sink (not used)
        false,  // use_provided_mask (not used)
        false,  // use_padded_mask (not used)
        false,  // use_joint_mask (not used)
        false,  // is_chunked (not used)
        scale_fp32,
        0,  // sliding_window_size (not used)
        lightweight_mask_enabled,
        chunked_enabled,
        chunked_q_local_padded_Nt,
        chunked_chunk_size_t>(
        0,  // Skt (not used)
        qk_in0_block_w,
        qk_subblock_w,
        qk_subblock_h,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        qk_num_blocks,
        out_in0_block_w,
        out_subblock_w,
        out_subblock_h,
        out_in0_num_subblocks,
        out_in1_num_subblocks,
        out_num_blocks,
        global_q_start,  // iter_q_start
        global_q_end,    // iter_q_end
        q_num_chunks,    // q_num_chunks (total per-head chunks: local + joint)
        0,               // local_q_start (not used)
        0,               // chunked_q_chunk_offset (not used)
        0,
        iter_k_chunk_end,
        q_chunk_tiles,
        k_chunk_tiles,
        v_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        0,  // mask_chunk_0 (not used)
        0,  // mask_chunk_1 (not used)
        ring_iter,
        ring_id,
        num_local_k_chunks,
        local_padded_Nt,
        logical_nt,
        ring_iter_needs_global_n_mask,
        ring_iter_needs_joint_n_mask,
        local_n_needs_masking,
        global_n_mask_chunk_id,
        local_n_mask_chunk_id,
        joint_n_mask_chunk_id,
        dfb_q_in,
        dfb_k_in,
        dfb_v_in,
        dfb_mask_in,
        dfb_col_identity,
        dfb_out_im_A,
        dfb_out_im_B,
        dfb_max_A,
        dfb_max_B,
        dfb_sum_A,
        dfb_sum_B,
        dfb_exp_max_diff,
        dfb_lse_in,
        dfb_lse_out,
        dfb_prev_out,
        dfb_out,
        dfb_qk_im_obj,
        dfb_identity_scale_in_obj,
        dfb_q_in,  // dfb_attention_sink (not used)
        dfb_scale_in_obj,
        dfb_q_in,  // dfb_windowed_k_range (not used)
        lw_mask,
        is_causal_ring_iter,
        skip_first_half_q,
        use_zigzag_balancing,
        is_last_ring_iter,
        chunked);
}
