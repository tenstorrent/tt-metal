// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/sentinel/compute_kernel_sentinel.h"
#include "llk_assert.h"
#include "sanitizer/api.h"
#ifdef TRISC_MATH
#include "llk_math_common_api.h"
#include "llk_math_unary_datacopy_api.h"
#include "llk_math_transpose_dest_api.h"
#endif
#ifdef TRISC_UNPACK
#include "llk_unpack_common_api.h"
#include "llk_unpack_A_api.h"
#endif

namespace ckernel {

#ifdef ARCH_QUASAR
// Quasar: a Float32 or Int32 operand takes the unpack-to-Dest transpose route. transpose_init, transpose_tile and
// transpose_block share this format check.
ALWI bool transpose_dst_format_is_32bit(std::uint32_t dst_format) {
    return (dst_format == (std::uint32_t)DataFormat::Float32) || (dst_format == (std::uint32_t)DataFormat::Int32);
}
#endif

// clang-format off
/**
 * Paired init function for transpose_tile. Must be preceded - exactly once, at the very top of the
 * kernel - by compute_kernel_hw_startup(icb, ocb), which performs the one-time hardware
 * configuration. transpose_init() then reconfigures the unpacker/math pipeline for the transpose op
 * and is the function to call before transpose_tile() (including when switching to transpose from
 * another op). For general information on init functions refer to any_init.
 *
 * | Argument | Description                                                 | Type     | Valid Range | Required |
 * |----------|-------------------------------------------------------------|----------|-------------|----------|
 * | icb      | The identifier of the circular buffer (CB) containing input | uint32_t | 0 to 31     | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void transpose_init(uint32_t icb, uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(icb, call_line);
#if defined(TRISC_MATH) || defined(TRISC_UNPACK)
    const std::uint32_t src_format = get_operand_src_format(icb);
    const std::uint32_t dst_format = get_operand_dst_format(icb);

#ifndef ARCH_QUASAR
    // Low-nibble compare intentionally matches both signed Int8 (14) and unsigned UInt8
    // (30 -> low nibble 0xE): both 8-bit integer formats need the int-FPU (ELWADD) A2D
    // reconstruct path.
    const bool is_8bit_int = (src_format & 0xf) == (std::uint32_t)DataFormat::Int8;
    const bool enable_unpack_to_dest = (dst_format == (std::uint32_t)DataFormat::Float32) ||
                                       (dst_format == (std::uint32_t)DataFormat::UInt32) ||
                                       (dst_format == (std::uint32_t)DataFormat::Int32);
    if (enable_unpack_to_dest) {
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
            true, false, icb)));
        MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE>(icb)));
        MATH((llk_math_transpose_dest_init<false, true>()));
    } else if (is_8bit_int) {
        // 8-bit integer (Int8/UInt8) transpose needs the int-FPU (ELWADD) A2D reconstruct path,
        // selected here via is_int_fpu_en. Ideally the LLK layer would infer this path from the
        // data format instead of selecting it here in the Compute API layer.
        // TODO: #46832.
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE>(true, true, icb)));
        MATH((llk_math_eltwise_unary_datacopy_init<
              DataCopyType::A2D,
              is_fp32_dest_acc_en,
              BroadcastType::NONE,
              true /*is_int_fpu_en*/>(icb)));
    } else {
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE>(true, true, icb)));
        MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE>(icb)));
    }
#else
    const bool enable_unpack_to_dest = transpose_dst_format_is_32bit(dst_format);
    if (enable_unpack_to_dest) {
        // UNP_DEST cannot transpose. transpose_tile returns the unpack loan before math transposes the tile in place.
        LLK_ASSERT(UnpackToDestEn, "32-bit transpose on Quasar requires unpack-to-dest to be enabled");
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
            false /*transpose_of_faces*/, false /*within_face_16x16_transpose*/, icb)));
#ifdef TRISC_MATH
        // On the unpack-to-dest route the datacopy init only sets the ALU config, which transpose_dest_init replaces.
        if (!(UnpackToDestEn && operand_fits_unpack_to_dest<false /*is_broadcast*/>(get_operand_id(icb)))) {
            llk_math_eltwise_unary_datacopy_init<
                ckernel::DataCopyType::A2D,
                is_fp32_dest_acc_en,
                BroadcastType::NONE,
                UnpackToDestEn>(icb);
        }
#endif
        MATH((llk_math_transpose_dest_init<true /*transpose_of_faces*/, is_fp32_dest_acc_en>(icb)));
    } else {
        UNPACK((llk_unpack_A_init<
                BroadcastType::NONE,
                false /*acc_to_dest*/,
                EltwiseBinaryReuseDestType::NONE,
                false /*unpack_to_dest*/>(true /*transpose_of_faces*/, true /*within_face_16x16_transpose*/, icb)));
        MATH((llk_math_eltwise_unary_datacopy_init<ckernel::DataCopyType::A2D, is_fp32_dest_acc_en>(icb)));
    }
#endif

#endif
}

// clang-format off
/**
 * Performs a 32x32 transpose operation *B[w,h] = A[h,w]* on a tile in the CB
 * at a given index and writes the result to the DST register at index
 * dst_tile_index. The DST register buffer must be in acquired state via
 * *acquire_dst* call.
 *
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                             | Type     | Valid Range                                    | Required |
 * |----------------|---------------------------------------------------------|----------|------------------------------------------------|----------|
 * | icb            | The identifier of the circular buffer (CB) containing A | uint32_t | 0 to 31                                        | True     |
 * | itile          | The index of tile A within the first CB                 | uint32_t | Must be less than the size of the CB           | True     |
 * | idst           | The index of the tile in DST REG for the result B       | uint32_t | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void transpose_tile(uint32_t icb, uint32_t itile, uint32_t idst) {
    LLK_SAN_FUNCTION();
#if defined(TRISC_MATH) || defined(TRISC_UNPACK)
    const std::uint32_t dst_format = get_operand_dst_format(icb);

#ifndef ARCH_QUASAR
    const bool enable_unpack_to_dest = (dst_format == (std::uint32_t)DataFormat::Float32) ||
                                       (dst_format == (std::uint32_t)DataFormat::UInt32) ||
                                       (dst_format == (std::uint32_t)DataFormat::Int32);
    if (enable_unpack_to_dest) {
        UNPACK(
            (llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(icb, itile)));
        UNPACK((llk_unpack_set_srcb_dummy_valid()));
        MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, UnpackToDestEn>(idst, icb)));
        MATH((llk_math_transpose_dest<false, true>(idst)));
    } else {
        UNPACK((llk_unpack_A<BroadcastType::NONE, false>(icb, itile)));
        MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE>(idst, icb)));
    }
#else
    const bool enable_unpack_to_dest = transpose_dst_format_is_32bit(dst_format);
    if (enable_unpack_to_dest) {
        // MOVD2B needs the dummy SrcB valid flag and must wait for the unpacker to finish writing to Dest.
        LLK_ASSERT(UnpackToDestEn, "32-bit transpose on Quasar requires unpack-to-dest to be enabled");
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
            icb, itile, idst)));
        UNPACK((llk_unpack_set_srcb_dummy_valid()));
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        MATH((llk_math_eltwise_unary_datacopy<
              ckernel::DataCopyType::A2D,
              is_fp32_dest_acc_en,
              BroadcastType::NONE,
              UnpackToDestEn>(idst, icb)));
        MATH((llk_math_transpose_dest<true /*transpose_of_faces*/, is_fp32_dest_acc_en>(idst)));
    } else {
        UNPACK((llk_unpack_A<BroadcastType::NONE, false /*acc_to_dest*/>(icb, itile)));
        MATH((llk_math_eltwise_unary_datacopy(idst, icb)));
    }
#endif
#endif
}

// clang-format off
/**
 * Performs a 32x32 transpose operation *B[w,h] = A[h,w]* on `ntiles` consecutive tiles from the input
 * CB, writing each result to a consecutive DST register slot. This is the uniform block entry point for
 * the transpose op group. It requires the same initialization as `transpose_tile` (`transpose_init`,
 * preceded once by `compute_kernel_hw_startup(icb, ocb)`) to have been called first, and gives the same
 * result as `ntiles` calls of `transpose_tile`. On Quasar, when the operand has a 32-bit Dest format (Float32
 * or Int32), unpacks to Dest and fits it, the block takes one MATH-to-UNPACK Dest loan; for 3 or more tiles it
 * unpacks in 2-tile chunks and releases each finished chunk's dummy SrcB valids so math transposes that chunk
 * while the unpacker fills the next chunk in disjoint slots of the same Dest region (one bank in SyncHalf, the full Dest in SyncFull). For 1 or 2 tiles in that case it
 * unpacks the whole block, returns the loan, then transposes each tile. Every other case is a loop over
 * `transpose_tile`. The DST register buffer must be in acquired state via *acquire_dst* call. This call is
 * blocking and is only available on the compute engine.
 *
 * NOTE: The `transpose_tile` loop used by the other cases is transitional. In the future this for-loop must be folded into a
 * hardware MOP / REPLAY buffer (as is being done for Quasar) so the whole block issues as a single
 * packed op; the blocking then lives in llk-lib without changing this signature. Tracked under the
 * Compute API Split effort (tt-metal#35739); the per-op push-down lands in tt-metal#47483.
 *
 * Return value: None
 *
 * | Argument       | Description                                                  | Type     | Valid Range                                    | Required |
 * |----------------|--------------------------------------------------------------|----------|------------------------------------------------|----------|
 * | icb            | The identifier of the circular buffer (CB) containing A      | uint32_t | 0 to 31                                        | True     |
 * | start_itile    | The index of the first tile A within the CB                  | uint32_t | Must be less than the size of the CB           | True     |
 * | start_idst     | The index of the first destination tile in DST REG           | uint32_t | Must be less than the acquired size of DST REG | True     |
 * | ntiles         | The number of consecutive tiles to transpose                 | uint32_t | start_idst + ntiles <= acquired DST REG size   | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void transpose_block(uint32_t icb, uint32_t start_itile, uint32_t start_idst, uint32_t ntiles) {
#if defined(ARCH_QUASAR) && (defined(TRISC_MATH) || defined(TRISC_UNPACK))
    if (transpose_dst_format_is_32bit(get_operand_dst_format(icb)) && UnpackToDestEn &&
        operand_fits_unpack_to_dest<false /*is_broadcast*/>(get_operand_id(icb))) {
        LLK_SAN_FUNCTION();
        // One Dest loan for the block. For ntiles >= 3, unpack in 2-tile chunks and drain UNPACK0 per chunk
        // before posting dummy SrcB valids, overlapping MATH on finished tiles with UNP_DEST on disjoint tiles
        // of the same Dest region. In SyncHalf the region is one bank, so the overlap stays off the other bank's
        // write port. In SyncFull the region spans both banks, so that bank isolation does not apply; only the
        // disjoint-tile property below keeps the overlap safe.
        // NOTE: This intentionally goes beyond the plain loan contract (FROM must not touch Dest until return):
        // MATH transposes finished chunks inside the loan. This is safe only because MATH reads a tile after its
        // chunk's dummy SrcB valids, which UNPACK posts after UNPACK0 drains that chunk's Dest writes, and the
        // chunks occupy disjoint tiles of one region. Do not reorder these steps or reuse this pattern elsewhere.
        constexpr uint32_t kChunk = 2;  // tiles per unpack chunk; blocks of at most kChunk tiles are not pipelined
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        if (ntiles > kChunk) {
#ifdef TRISC_UNPACK
            for (uint32_t c = 0; c < ntiles; c += kChunk) {
                const uint32_t chunk = (ntiles - c < kChunk) ? (ntiles - c) : kChunk;
                llk_unpack_A_block<
                    BroadcastType::NONE,
                    false /*acc_to_dest*/,
                    EltwiseBinaryReuseDestType::NONE,
                    UnpackToDestEn>(icb, start_itile + c, chunk, start_idst + c);
                // Raw STALLWAIT: no llk wrapper exists for draining UNPACK0 before the dummy SrcB valid; it
                // must sit between the chunk unpack and the valid post.
                TTI_STALLWAIT(p_stall::STALL_UNPACK, 0, 0, p_stall::UNPACK0);
                for (uint32_t j = 0; j < chunk; ++j) {
                    llk_unpack_set_srcb_dummy_valid();
                }
            }
#endif
#ifdef TRISC_MATH
            for (uint32_t i = 0; i < ntiles; ++i) {
                llk_math_transpose_dest<true /*transpose_of_faces*/, is_fp32_dest_acc_en>(start_idst + i);
            }
#endif
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        } else {
            UNPACK((llk_unpack_A_block<
                    BroadcastType::NONE,
                    false /*acc_to_dest*/,
                    EltwiseBinaryReuseDestType::NONE,
                    UnpackToDestEn>(icb, start_itile, ntiles, start_idst)));
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            for (uint32_t i = 0; i < ntiles; ++i) {
                UNPACK((llk_unpack_set_srcb_dummy_valid()));
                MATH((llk_math_transpose_dest<true /*transpose_of_faces*/, is_fp32_dest_acc_en>(start_idst + i)));
            }
        }
        return;
    }
#endif
    for (uint32_t i = 0; i < ntiles; ++i) {
        transpose_tile<is_fp32_dest_acc_en>(icb, start_itile + i, start_idst + i);
    }
}

}  // namespace ckernel
