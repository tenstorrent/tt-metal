// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common.h"
#include "api/compute/sentinel/compute_kernel_sentinel.h"
#include "llk_assert.h"
#ifdef TRISC_MATH
#include "llk_math_common_api.h"
#include "llk_math_binary_api.h"
#include "llk_math_matmul_api.h"
#include "llk_math_common.h"
#include "llk_math_unary_datacopy_api.h"
#endif
#ifdef TRISC_UNPACK
#include "llk_unpack_common_api.h"
#include "llk_unpack_AB_api.h"
#include "llk_unpack_A_api.h"
#endif
#ifdef TRISC_PACK
#include "llk_pack.h"
#include "llk_pack_common.h"
#endif

namespace ckernel {

// BroadcastType::NONE is a pass through: llk_unpack_A leaves the tile in SrcA and never raises a SrcB
// data valid (Tensix only zero-fills SrcB), so the math thread must read it back with A2D. Using B2D
// would copy zeros, wait on a SrcB data valid that never arrives and never clear SrcA's data valid,
// hanging the unpacker on the next tile. The broadcast modes leave the tile in SrcB, so they use B2D.
template <BroadcastType bcast_type>
constexpr DataCopyType unary_bcast_data_copy_type =
    (bcast_type == BroadcastType::NONE) ? DataCopyType::A2D : DataCopyType::B2D;

// exact_col_bcast: COL keeps -0.0 and NaN in a 16-bit DEST (MOVB2D, slower than ELWADD).
// keep_zero_sign = false: -0.0 and subnormals land in DEST as +0.0, for SFPU ops that mishandle them.
template <
    BroadcastType bcast_type,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    bool exact_col_bcast = false,
    bool keep_zero_sign = true>
ALWI void unary_bcast_init(uint32_t icb) {
    static_assert(
        !exact_col_bcast || bcast_type == BroadcastType::COL, "exact_col_bcast applies only to COL broadcast");
    static_assert(keep_zero_sign || !exact_col_bcast, "exact_col_bcast keeps -0.0");
    // NOTE: no call_line parameter here — a defaulted call_line would let a stale 2-arg
    // unary_bcast_init(icb, ocb) call (the removed full init) compile with ocb silently taken as
    // call_line. The sentinel still tracks the operand; only the source line for this specific call
    // is attributed to bcast.h.
    state_configure(icb, __builtin_LINE());

#ifndef ARCH_QUASAR
    // 32bit formats are implemented using unpack to dest, since SrcB is only 19bits wide
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    const std::uint32_t dst_format = get_operand_dst_format(icb);
    const bool enable_unpack_to_dest = (dst_format == (std::uint32_t)DataFormat::Float32) ||
                                       (dst_format == (std::uint32_t)DataFormat::UInt32) ||
                                       (dst_format == (std::uint32_t)DataFormat::Int32);

    if (enable_unpack_to_dest) {
        UNPACK((llk_unpack_A_init<bcast_type, false, EltwiseBinaryReuseDestType::NONE, true>(
            false, false /*transpose within 16x16 face*/, icb)));
        MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, is_fp32_dest_acc_en, bcast_type>(icb)));
    } else {
        UNPACK((llk_unpack_A_init<bcast_type, false, EltwiseBinaryReuseDestType::NONE, false>(
            false, false /*transpose within 16x16 face*/, icb)));
        MATH((llk_math_eltwise_unary_datacopy_init<
              unary_bcast_data_copy_type<bcast_type>,
              is_fp32_dest_acc_en,
              bcast_type,
              false /*is_int_fpu_en*/,
              PackMode::Default,
              false /*acc_to_dest*/,
              exact_col_bcast>(icb)));
        if constexpr (bcast_type != BroadcastType::COL || exact_col_bcast || !keep_zero_sign) {
            // Same Src zero-flag policy as copy_init; otherwise MOVB2D flushes bf16 -0.0 to +0.0.
            MATH((ckernel::math::_configure_copy_zero_flag_state_(dst_format, keep_zero_sign)));
        }
    }
#endif
#else
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    // Always broadcasts from SrcB (B2D). A broadcast in place on Dest is copy_init_to_dest + broadcast_dest_init.
    UNPACK((llk_unpack_A_init<
            bcast_type,
            false /*acc_to_dest*/,
            EltwiseBinaryReuseDestType::NONE,
            false /*unpack_to_dest*/>(false /*transpose_of_faces*/, false /*within_face_16x16_transpose*/, icb)));
    MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::B2D, is_fp32_dest_acc_en, bcast_type>(icb)));
#endif
#endif
}

template <BroadcastType bcast_type, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void unary_bcast(uint32_t icb, uint32_t in_tile_index, uint32_t dst_tile_index) {
#ifndef ARCH_QUASAR
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    // 32bit formats are implemented using unpack to dest, since SrcB is only 19bits wide
    const std::uint32_t dst_format = get_operand_dst_format(icb);
    const bool enable_unpack_to_dest = (dst_format == (std::uint32_t)DataFormat::Float32) ||
                                       (dst_format == (std::uint32_t)DataFormat::UInt32) ||
                                       (dst_format == (std::uint32_t)DataFormat::Int32);

    if (enable_unpack_to_dest) {
        UNPACK((llk_unpack_A<bcast_type, false, EltwiseBinaryReuseDestType::NONE, true>(icb, in_tile_index)));
        MATH((
            llk_math_eltwise_unary_datacopy<DataCopyType::A2D, is_fp32_dest_acc_en, bcast_type, true>(dst_tile_index, icb)));
    } else {
        UNPACK((llk_unpack_A<bcast_type, false, EltwiseBinaryReuseDestType::NONE, false>(icb, in_tile_index)));
        MATH((llk_math_eltwise_unary_datacopy<
              unary_bcast_data_copy_type<bcast_type>,
              is_fp32_dest_acc_en,
              bcast_type,
              false>(dst_tile_index, icb)));
    }
#endif
#else
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    // Broadcast mode is fixed in unary_bcast_init. Always through SrcB, so no Dest loan. A broadcast in place on Dest
    // is copy_tile_to_dest + broadcast_dest_tile.
    UNPACK((llk_unpack_A<bcast_type, false, EltwiseBinaryReuseDestType::NONE, false /*unpack_to_dest*/>(
        icb, in_tile_index, dst_tile_index)));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::B2D, is_fp32_dest_acc_en, bcast_type>(dst_tile_index, icb)));
#endif
#endif
}

template <BroadcastType bcast_type>
ALWI void unary_bcast_uninit(uint32_t icb) {
#ifndef ARCH_QUASAR
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    const std::uint32_t dst_format = get_operand_dst_format(icb);
    const bool enable_unpack_to_dest = (dst_format == (std::uint32_t)DataFormat::Float32) ||
                                       (dst_format == (std::uint32_t)DataFormat::UInt32) ||
                                       (dst_format == (std::uint32_t)DataFormat::Int32);

    UNPACK((llk_unpack_A_uninit<bcast_type>()));

    if (enable_unpack_to_dest) {
        MATH((llk_math_eltwise_unary_datacopy_uninit<bcast_type, true>()));
    } else {
        MATH((llk_math_eltwise_unary_datacopy_uninit<bcast_type, false>()));
    }
#endif
#else
    UNPACK((llk_unpack_A_uninit<bcast_type>()));
    // Quasar's llk_math_eltwise_unary_datacopy_uninit is a no-op, so no runtime dispatch on dst format is needed here.
    MATH((llk_math_eltwise_unary_datacopy_uninit<bcast_type>()));
#endif
}

#ifdef ARCH_QUASAR
// clang-format off
/**
 * Broadcast in place on Dest (Quasar only), math only: the unary broadcast without its own unpack. The tiles are first
 * put in Dest by the caller with copy_init_to_dest + copy_tile_to_dest / copy_block_to_dest under one
 * tile_regs_borrow<FROM, DstClient::UNPACK> / tile_regs_return pair. Then broadcast_dest_init + broadcast_dest_tile /
 * broadcast_dest_block broadcast the data already in Dest, with the broadcast source rows of each tile taken from
 * Dest: ROW = row 0, COL = column 0, SCALAR = element [0,0]. The operand width must match the DEST width (32-bit
 * operand with a 32-bit DEST), like the unpack-to-dest route of unary_bcast.
 *
 *     copy_init_to_dest(icb);
 *     tile_regs_acquire();
 *     tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
 *     copy_block_to_dest(icb, 0, 0, n);
 *     tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
 *     broadcast_dest_init<BroadcastType::ROW>(icb);
 *     broadcast_dest_block<BroadcastType::ROW>(0, n);
 *     tile_regs_commit();
 *
 * | Argument | Description                                                  | Type     | Valid Range | Required |
 * |----------|--------------------------------------------------------------|----------|-------------|----------|
 * | icb      | The CB the tiles were unpacked from (format and tile shape)  | uint32_t | 0 to 31     | True     |
 */
// clang-format on
template <BroadcastType bcast_type, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void broadcast_dest_init(uint32_t icb) {
    static_assert(bcast_type != BroadcastType::NONE, "broadcast_dest_init: BroadcastType::NONE is not a broadcast");
    MATH((llk_math_broadcast_dest_init<bcast_type, is_fp32_dest_acc_en>(icb)));
}

// clang-format off
/**
 * Broadcasts the tile at DST[dst_tile_index] in place. The tile must already be in Dest and the borrow returned (see
 * broadcast_dest_init). The unpack thread only issues the dummy SrcB valid flag that math's MOVD2B waits on.
 *
 * | Argument       | Description                              | Type     | Valid Range                                    | Required |
 * |----------------|------------------------------------------|----------|------------------------------------------------|----------|
 * | dst_tile_index | The index of the tile in the DST register | uint32_t | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <BroadcastType bcast_type>
ALWI void broadcast_dest_tile(uint32_t dst_tile_index) {
    UNPACK((llk_unpack_set_srcb_dummy_valid()));
    MATH((llk_math_broadcast_dest(dst_tile_index)));
}

// clang-format off
/**
 * Broadcasts `ntiles` consecutive tiles in place, DST[start_dst_tile_index ... start_dst_tile_index + ntiles - 1].
 * Same requirements as broadcast_dest_tile.
 *
 * | Argument             | Description                                  | Type     | Valid Range                                        | Required |
 * |----------------------|----------------------------------------------|----------|----------------------------------------------------|----------|
 * | start_dst_tile_index | The index of the first tile in the DST register | uint32_t | start_dst_tile_index + ntiles <= acquired DST size | True     |
 * | ntiles               | The number of consecutive tiles to broadcast | uint32_t | N/A                                                | True     |
 */
// clang-format on
template <BroadcastType bcast_type>
ALWI void broadcast_dest_block(uint32_t start_dst_tile_index, uint32_t ntiles) {
    for (uint32_t i = 0; i < ntiles; ++i) {
        broadcast_dest_tile<bcast_type>(start_dst_tile_index + i);
    }
}
#endif  // ARCH_QUASAR

/**
 * Shorthand template instantiation of sub_tiles_bcast.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sub_tiles_bcast_cols(uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst) {
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB,
          BroadcastType::COL,
          is_fp32_dest_acc_en,
          MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::COL>(icb0, icb1, itile0, itile1)));
}

/**
 * Shorthand template instantiation of sub_tiles_bcast.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sub_tiles_bcast_scalar(uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst) {
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB,
          BroadcastType::SCALAR,
          is_fp32_dest_acc_en,
          MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::SCALAR>(icb0, icb1, itile0, itile1)));
}

/**
 * Shorthand template instantiation of mul_tiles_bcast.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mul_tiles_bcast_cols(uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst) {
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::COL,
          is_fp32_dest_acc_en,
          MATH_FIDELITY,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::COL>(icb0, icb1, itile0, itile1)));
}

/**
 * Shorthand template instantiation of mul_tiles_bcast.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mul_tiles_bcast_rows(
    uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst, uint32_t bcast_row_idx = 0) {
#ifdef ARCH_QUASAR
    LLK_ASSERT(bcast_row_idx == 0, "non-default bcast_row_idx not supported on Quasar");
#endif
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::ROW,
          is_fp32_dest_acc_en,
          MATH_FIDELITY,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::ROW>(icb0, icb1, itile0, itile1, bcast_row_idx)));
}

/**
 * Please refer to documentation for add_tiles_bcast
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void add_tiles_bcast_rows(
    uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst, uint32_t bcast_row_idx = 0) {
#ifdef ARCH_QUASAR
    LLK_ASSERT(bcast_row_idx == 0, "non-default bcast_row_idx not supported on Quasar");
#endif
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD,
          BroadcastType::ROW,
          is_fp32_dest_acc_en,
          MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::ROW>(icb0, icb1, itile0, itile1, bcast_row_idx)));
}

/**
 * Shorthand template instantiation of sub_tiles_bcast.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sub_tiles_bcast_rows(
    uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst, uint32_t bcast_row_idx = 0) {
#ifdef ARCH_QUASAR
    LLK_ASSERT(bcast_row_idx == 0, "non-default bcast_row_idx not supported on Quasar");
#endif
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB,
          BroadcastType::ROW,
          is_fp32_dest_acc_en,
          MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::ROW>(icb0, icb1, itile0, itile1, bcast_row_idx)));
}

/**
 * Please refer to documentation for add_tiles_bcast
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void add_tiles_bcast_cols(uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst) {
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD,
          BroadcastType::COL,
          is_fp32_dest_acc_en,
          MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::COL>(icb0, icb1, itile0, itile1)));
}

/**
 * Please refer to documentation for add_tiles_bcast
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void add_tiles_bcast_scalar(uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst) {
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD,
          BroadcastType::SCALAR,
          is_fp32_dest_acc_en,
          MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::SCALAR>(icb0, icb1, itile0, itile1)));
}

/*
Internal helper function for all broadcast ops
*/
template <EltwiseBinaryType tBcastOp, BroadcastType tBcastDim, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void any_tiles_bcast(
    uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst, uint32_t bcast_row_idx = 0) {
#ifdef ARCH_QUASAR
    // bcast_row_idx is only consumed by the ROW broadcast path; it is ignored by the Quasar LLK.
    if constexpr (tBcastDim == BroadcastType::ROW) {
        LLK_ASSERT(bcast_row_idx == 0, "non-default bcast_row_idx not supported on Quasar");
    }
#endif
    MATH((llk_math_eltwise_binary<tBcastOp, tBcastDim, is_fp32_dest_acc_en, MATH_FIDELITY, EltwiseBinaryReuseDestType::NONE>(
        icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<tBcastDim>(icb0, icb1, itile0, itile1, bcast_row_idx)));
}

// clang-format off
/**
 * This documentation applies to either one of the 3 broadcast operation variants -
 * *add_tiles_bcast*, *sub_tiles_bcast* and *mul_tiles_bcast*.
 *
 * The description below describes *add_tiles_bcast*, the other 2 operations
 * use the same definition with the corresponding substitution of the math
 * operator.
 *
 * Performs a broadcast-operation *C=A+B* of tiles in two CBs at given indices
 * and writes the result to the DST register at index dst_tile_index. The DST
 * register buffer must be in acquired state via *acquire_dst* call. This call
 * is blocking and is only available on the compute engine.
 *
 * Broadcasting semantics are defined as follows:
 *
 * For *dim==BroadcastType::COL*, the input in *B* is expected to be a single tile with a
 * filled 0-column and zeros elsewhere.  The result is *C[h, w] = A[h,w] + B[w]*
 *
 * For *dim==Dim::C*, the input in *B* is expected to be a single tile with a
 * filled 0-row, and zeros elsewhere.  The result is *C[h, w] = A[h,w] + B[h]*
 *
 * For *dim==Dim::RC*, the input in *B* is expected to be a single tile with a
 * filled single value at location [0,0], and zeros elsewhere.  The result is
 * *C[h, w] = A[h,w] + B[0,0]*
 *
 * Return value: None
 *
 * DOX-TODO(AP): verify that the bcast tile is actually required to be filled
 * with zeros.
 *
 * | Argument       | Description                                              | Type          | Valid Range                                    | Required |
 * |----------------|----------------------------------------------------------|---------------|------------------------------------------------|----------|
 * | tBcastDim      | Broadcast dimension                                      | BroadcastType | One of Dim::R, Dim::C, Dim::RC.                | True     |
 * | in0_cb_id      | The identifier of the circular buffer (CB) containing A  | uint32_t      | 0 to 31                                        | True     |
 * | in1_cb_id      | The identifier of the circular buffer (CB) containing B  | uint32_t      | 0 to 31                                        | True     |
 * | in0_tile_index | The index of tile A within the first CB                  | uint32_t      | Must be less than the size of the CB           | True     |
 * | in1_tile_index | The index of tile B within the second CB                 | uint32_t      | Must be less than the size of the CB           | True     |
 * | dst_tile_index | The index of the tile in DST REG for the result C        | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <BroadcastType tBcastDim, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void add_tiles_bcast(
    uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst, uint32_t bcast_row_idx = 0) {
    any_tiles_bcast<EltwiseBinaryType::ELWADD, tBcastDim, is_fp32_dest_acc_en>(
        icb0, icb1, itile0, itile1, idst, bcast_row_idx);
}

/**
 * Please refer to documentation for *add_tiles_bcast*.
 */
template <BroadcastType tBcastDim, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sub_tiles_bcast(
    uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst, uint32_t bcast_row_idx = 0) {
    any_tiles_bcast<EltwiseBinaryType::ELWSUB, tBcastDim, is_fp32_dest_acc_en>(
        icb0, icb1, itile0, itile1, idst, bcast_row_idx);
}

/**
 * Please refer to documentation for *add_tiles_bcast*.
 */
template <BroadcastType tBcastDim, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mul_tiles_bcast(
    uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst, uint32_t bcast_row_idx = 0) {
    any_tiles_bcast<EltwiseBinaryType::ELWMUL, tBcastDim, is_fp32_dest_acc_en>(
        icb0, icb1, itile0, itile1, idst, bcast_row_idx);
}

/**
 * Performs a first-call or switch-from-another-op tile hw reconfiguration step needed for add_bcast_rows to be executed
 * correctly. Required to be called before add_tiles_bcast if using column as broadcast type
 */
ALWI void add_bcast_rows_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW, MathFidelity::LoFi>(icb0, icb1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::ROW>(icb0, icb1)));
}

/**
 * Performs a first-call or switch-from-another-op tile hw reconfiguration step needed for sub_tiles_bcast_rows to be
 * executed correctly.
 */
ALWI void sub_bcast_rows_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::ROW, MathFidelity::LoFi>(icb0, icb1)));
    // FIXME: API Update needed in compute kernel?
    UNPACK((llk_unpack_AB_init<BroadcastType::ROW>(icb0, icb1)));
}

/**
 * Performs a first-call or switch-from-another-op tile hw reconfiguration step needed for add_bcast_cols to be executed
 * correctly. Required to be called before add_tiles_bcast if using column as broadcast type
 */
ALWI void add_bcast_cols_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::COL, MathFidelity::LoFi>(icb0, icb1)));
    // FIXME: API Update needed in compute kernel?
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(icb0, icb1)));
}

/**
 * Performs a first-call or switch-from-another-op tile hw reconfiguration step needed for add_bcast_scalar to be
 * executed correctly.
 */
ALWI void add_bcast_scalar_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::SCALAR, MathFidelity::LoFi>(
        icb0, icb1)));
    // FIXME: API Update needed in compute kernel?
    UNPACK((llk_unpack_AB_init<BroadcastType::SCALAR>(icb0, icb1)));
}

/**
 * Performs a first-call or switch-from-another-op tile hw reconfiguration step needed for mul_bcast_cols to be executed
 * correctly.
 */
ALWI void mul_bcast_scalar_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::SCALAR, MATH_FIDELITY>(icb0, icb1)));
    // FIXME: API Update needed in compute kernel?
    UNPACK((llk_unpack_AB_init<BroadcastType::SCALAR>(icb0, icb1)));
}

/**
 * Performs a broadcast-multiply of a tile from icb0[itile0] with a scalar encoded as a tile from icb1[itile1].
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mul_tiles_bcast_scalar(uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst) {
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::SCALAR,
          is_fp32_dest_acc_en,
          MATH_FIDELITY,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::SCALAR>(icb0, icb1, itile0, itile1)));
}

// clang-format off
/**
 * Performs a first-call or switch-from-another-op tile hw reconfiguration step needed for mul_bcast_cols to be executed
 * correctly.
 *
 * With acc_to_dest, every following *mul_tiles_bcast_cols* accumulates into its destination tile rather than
 * overwriting it: DST[idst] += A * column 0 of B. That makes a column-broadcast multiply a MAC, so a weighted sum over
 * several input tiles lands in one DST tile without an intermediate CB.
 *
 * | Argument    | Description                                                          | Type     | Valid Range | Required |
 * |-------------|----------------------------------------------------------------------|----------|-------------|----------|
 * | icb0        | CB whose tile is unpacked into SrcA (operand A)                      | uint32_t | 0 to 31     | True     |
 * | icb1        | CB whose tile is unpacked into SrcB (operand B, column 0 broadcast)  | uint32_t | 0 to 31     | True     |
 * | acc_to_dest | If true, operation = A * B + dst_tile_idx of mul_tiles_bcast_cols    | bool     | 0,1         | False    |
 */
// clang-format on
ALWI void mul_bcast_cols_init(
    uint32_t icb0, uint32_t icb1, bool acc_to_dest = false, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MATH_FIDELITY>(
        icb0, icb1, acc_to_dest)));
    // FIXME: API Update needed in compute kernel?
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(icb0, icb1)));
}

/**
 * Performs a switch-from-another-op tile hw reconfiguration step needed for mul_bcast_rows to be executed correctly.
 */
ALWI void mul_bcast_rows_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::ROW, MATH_FIDELITY>(icb0, icb1)));
    // FIXME: API Update needed in compute kernel?
    UNPACK((llk_unpack_AB_init<BroadcastType::ROW>(icb0, icb1)));
}

/**
 * Performs a first-call or switch-from-another-op tile hw reconfiguration step needed for sub_bcast_cols to be executed
 * correctly.
 */
ALWI void sub_bcast_cols_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::COL, MathFidelity::LoFi>(icb0, icb1)));
    // FIXME: API Update needed in compute kernel?
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(icb0, icb1)));
}

/**
 * Performs a first-call or switch-from-another-op tile hw reconfiguration step needed for sub_tiles_bcast_scalar to be
 * executed correctly.
 */
ALWI void sub_bcast_scalar_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::SCALAR, MathFidelity::LoFi>(
        icb0, icb1)));
    // FIXME: API Update needed in compute kernel?
    UNPACK((llk_unpack_AB_init<BroadcastType::SCALAR>(icb0, icb1)));
}


// clang-format off
/**
 * Canonical broadcast binary init (generic op/dim). Configures the math + unpack pipeline for a
 * broadcast binary op. The one-time hardware configuration must already have been performed via
 * compute_kernel_hw_startup(icb0, icb1, ocb) at the start of MAIN (mirrors eltwise_binary.h). For the
 * fixed op/dim entry points with their historical fidelity, use the
 * {add,sub,mul}_bcast_{rows,cols,scalar}_init wrappers.
 *
 * | Param Type | Name      | Description                               | Type              | Valid Range | Required |
 * |------------|-----------|-------------------------------------------|-------------------|-------------|----------|
 * | Template   | tBcastOp  | The binary op (ELWADD / ELWSUB / ELWMUL)  | EltwiseBinaryType | N/A         | True     |
 * | Template   | tBcastDim | The broadcast dim (ROW / COL / SCALAR)    | BroadcastType     | N/A         | True     |
 * | Function   | icb0      | CB containing A                           | uint32_t          | 0 to 31     | True     |
 * | Function   | icb1      | CB containing B                           | uint32_t          | 0 to 31     | True     |
 */
// clang-format on
template <EltwiseBinaryType tBcastOp, BroadcastType tBcastDim>
ALWI void bcast_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<tBcastOp, tBcastDim, MATH_FIDELITY>(icb0, icb1)));
    UNPACK((llk_unpack_AB_init<tBcastDim>(icb0, icb1)));
}

}  // namespace ckernel
