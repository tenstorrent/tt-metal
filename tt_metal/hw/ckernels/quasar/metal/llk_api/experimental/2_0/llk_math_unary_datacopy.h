// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK math datacopy: same names and signatures as Blackhole's experimental/2_0/llk_math_unary_datacopy.h.

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_transpose_dest_api.h"  // llk_math_transpose_dest (takes no operand)
#include "llk_math_unary_broadcast.h"

/**
 * @brief Init for SrcA -> Dest datacopy of one tile of shape DESC.shape (ALU formats + MOP), or with a broadcast the
 * SrcB -> Dest broadcast copy (B2D) of one 32x32 tile.
 * @tparam exact_col_bcast: no effect here, as in the legacy Quasar unary broadcast init.
 */
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    DataCopyType type = DataCopyType::A2D,
    bool is_fp32_dest_acc_en = false,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en = false,
    PackMode pack_mode = PackMode::Default,
    bool acc_to_dest = false,
    bool exact_col_bcast = false>
inline void llk_math_eltwise_unary_datacopy_init() {
    static_assert(
        (type == DataCopyType::A2D) == (src_b_bcast_type == BroadcastType::NONE) && !is_int_fpu_en &&
            (pack_mode == PackMode::Default || pack_mode == PackMode::Tilize) && !acc_to_dest,
        "Quasar 2.0 llk_math_eltwise_unary_datacopy_init: A2D datacopy, or B2D with a broadcast, only.");
    if constexpr (src_b_bcast_type != BroadcastType::NONE) {
        constexpr DataFormat srcb = ckernel::experimental::llk_detail::src_format(DESC.format, is_fp32_dest_acc_en);
        ckernel::experimental::llk_detail::math_alu_formats<is_fp32_dest_acc_en>(srcb, srcb);
        _llk_math_eltwise_unary_broadcast_init_<src_b_bcast_type, is_fp32_dest_acc_en, false /*unpack_to_dest*/>(
            DESC.shape);
    } else {
        ckernel::experimental::llk_detail::math_alu_formats<is_fp32_dest_acc_en>(DESC.format, DESC.format);
        _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(DESC.shape);
    }
}

/** @brief Quasar has no Src zero-substitution flag to program for a copy: nothing to do, whatever keep_zero_sign. */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false, bool keep_zero_sign = true>
inline void llk_math_eltwise_unary_datacopy_zero_flag_init() {}

/** @brief Copy the SrcA tile (or with a broadcast the SrcB tile) into Dest tile `dst_index`. */
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    DataCopyType type = DataCopyType::A2D,
    bool is_fp32_dest_acc_en = false,
    BroadcastType src_b_bcast_type = BroadcastType::NONE>
inline void llk_math_eltwise_unary_datacopy(const std::uint32_t dst_index) {
    LLK_ASSERT(
        (dst_index <
         ckernel::trisc::
             get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>()),
        "datacopy: Dest tile exceeds the Dest section");
    if constexpr (src_b_bcast_type != BroadcastType::NONE) {
        _llk_math_eltwise_unary_broadcast_(dst_index);
    } else {
        _llk_math_eltwise_unary_datacopy_(dst_index);
    }
}

/** @brief Math side of an unpack-to-Dest copy init. On Quasar the unpacker writes Dest alone: nothing to program. */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_math_unpack_to_dest_init() {}

/**
 * @brief Math side of one unpack-to-Dest tile. On Quasar the unpacker writes Dest alone (the caller lends Dest with
 * one experimental::tile_regs_borrow<MATH, UNPACK> around the block), so math only checks the Dest index.
 */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_math_unpack_to_dest(const std::uint32_t dst_index) {
    LLK_ASSERT(
        (dst_index <
         ckernel::trisc::
             get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>()),
        "copy: Dest tile exceeds the Dest section");
}

/**
 * @brief Init of the Dest-only transpose of 32-bit data: the moves' ALU setup, then the LLK init. For 32-bit Dest data
 * the moves' formats do not depend on the data's format (the LLK sets them itself), so this takes no operand. A
 * following math init sees another tracked ALU state and programs its own.
 */
template <bool transpose_of_faces = true, bool EN_32BIT_DEST = false>
inline void llk_math_transpose_dest_init() {
    static_assert(
        EN_32BIT_DEST && DST_ACCUM_MODE,
        "transpose_dest (Quasar 2.0): 32-bit Dest data only; a 16-bit format takes transpose_init / transpose_tile.");
    _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, EN_32BIT_DEST>(DataFormat::Float32, DataFormat::Float32);
    _llk_math_transpose_dest_init_<transpose_of_faces, EN_32BIT_DEST>();
}
