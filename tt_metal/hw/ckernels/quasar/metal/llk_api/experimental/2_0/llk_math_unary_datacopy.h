// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK math datacopy: same names and signatures as Blackhole's experimental/2_0/llk_math_unary_datacopy.h.

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_dest_borrow.h"

/**
 * @brief Init for SrcA -> Dest datacopy of one tile of shape DESC.shape (ALU formats + MOP). A Float32 operand at a
 * 32-bit Dest never enters SrcA (it takes the unpack-to-dest path), so its init leaves math untouched.
 */
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    DataCopyType type = DataCopyType::A2D,
    bool is_fp32_dest_acc_en = false,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en = false,
    PackMode pack_mode = PackMode::Default,
    bool acc_to_dest = false>
inline void llk_math_eltwise_unary_datacopy_init() {
    static_assert(
        type == DataCopyType::A2D && src_b_bcast_type == BroadcastType::NONE && !is_int_fpu_en &&
            pack_mode == PackMode::Default && !acc_to_dest,
        "Quasar 2.0 llk_math_eltwise_unary_datacopy_init: A2D datacopy only.");
    if constexpr (!(is_fp32_dest_acc_en && DESC.format == DataFormat::Float32)) {
        ckernel::experimental::llk_detail::math_alu_formats<is_fp32_dest_acc_en>(DESC.format, DESC.format);
        _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(
            DESC.shape.total_num_faces() * DESC.shape.face_r_dim /*num_rows_per_matrix*/, 1 /*num_matrices*/);
    }
}

/** @brief Quasar has no Src zero-substitution flag to program for a copy: nothing to do. */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_math_eltwise_unary_datacopy_zero_flag_init() {}

/**
 * @brief Copy the SrcA tile into Dest tile `dst_index`. With unpack_to_dest the unpacker writes Dest: math only lends
 * it the Dest section for the tile.
 */
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    DataCopyType type = DataCopyType::A2D,
    bool is_fp32_dest_acc_en = false,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool unpack_to_dest = false,
    bool acc_to_dest = false>
inline void llk_math_eltwise_unary_datacopy(const std::uint32_t dst_index) {
    if constexpr (unpack_to_dest) {
        _llk_tile_regs_borrow_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
        _llk_tile_regs_return_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
    } else {
        LLK_ASSERT(
            (dst_index <
             ckernel::trisc::
                 get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>()),
            "datacopy: Dest tile exceeds the Dest section");
        _llk_math_eltwise_unary_datacopy_(dst_index);
    }
}
