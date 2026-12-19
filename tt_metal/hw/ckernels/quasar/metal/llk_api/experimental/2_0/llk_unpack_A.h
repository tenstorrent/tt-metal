// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK unpack A: same names and signatures as Blackhole's experimental/2_0/llk_unpack_A.h. One operand to
// SrcA (Unp0, fixed buffer-descriptor id) with llk_unpack_A*, or straight to Dest with llk_unpack_A_to_dest*.

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"
#include "llk_unpack_unary_operand.h"
#include "llk_unpack_unary_operand_to_dest.h"

/**
 * @brief Init for unpacking one operand to SrcA: Unp0 descriptor at `l1_base`, register formats, one-tile MOP.
 * @tparam DESC: Operand descriptor.
 * @param l1_base: Buffer-descriptor base (16B units); tile indices of @ref llk_unpack_A are relative to it.
 */
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    BroadcastType BType = BroadcastType::NONE,
    bool acc_to_dest = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE>
__attribute__((noinline)) void llk_unpack_A_init(
    [[maybe_unused]] const std::uint32_t transpose_of_faces = 0,
    [[maybe_unused]] const std::uint32_t within_face_16x16_transpose = 0,
    const std::uint32_t l1_base = 0) {
    static_assert(
        BType == BroadcastType::NONE && !acc_to_dest && binary_reuse_dest == EltwiseBinaryReuseDestType::NONE,
        "Quasar 2.0 llk_unpack_A_init: no broadcast, Dest accumulation or Dest reuse.");
    LLK_ASSERT(
        transpose_of_faces == 0 && within_face_16x16_transpose == 0, "Quasar 2.0 llk_unpack_A_init: no transpose");
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        DESC.shape, l1_base, static_cast<std::uint32_t>(DESC.format));
    constexpr std::uint8_t bfd = ckernel::trisc::BFD_ID_UNP0;
    _llk_unpack_configure_unary_<p_unpacr::UNP_A>(DESC.format);
    if constexpr (is_fp32_dest_acc_en) {
        // At a 32-bit Dest this MOP retags SrcB through unpacker 1, which may still hold a Float32 operand's
        // format (e.g. from hw_startup); SrcB does not take Float32, so set it to this operand's format (as
        // legacy does).
        _llk_unpack_configure_unary_<p_unpacr::UNP_B>(DESC.format);
    }
    _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, false /*TRANSPOSE_EN*/, is_fp32_dest_acc_en>(
        bfd, DESC.shape, 1 /*num_tiles*/);
    ckernel::experimental::llk_detail::tdma_guard_set_base<ckernel::experimental::llk_detail::UNP0>(l1_base);
}

/** @brief Unpack L1 tile `l1_tile` (relative to the init's base) into SrcA. */
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    BroadcastType BType = BroadcastType::NONE,
    bool acc_to_dest = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE>
inline void llk_unpack_A(const std::uint32_t l1_tile, [[maybe_unused]] const std::uint32_t dst_index = 0) {
    ckernel::experimental::llk_detail::tdma_guard_note<ckernel::experimental::llk_detail::UNP0>();
    _llk_unpack_unary_operand_<p_unpacr::UNP_A>(l1_tile, DESC.shape);
}

/**
 * @brief Init for unpacking one operand straight to Dest: Unp0 descriptor at `l1_base`, register format, UNP_DEST MOP.
 * Full 32x32 tiles only (the to-Dest placer steps Dest in whole tiles).
 * @tparam DESC: Operand descriptor.
 * @param l1_base: Buffer-descriptor base (16B units); tile indices of @ref llk_unpack_A_to_dest are relative to it.
 */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
__attribute__((noinline)) void llk_unpack_A_to_dest_init(const std::uint32_t l1_base = 0) {
    static_assert(
        DESC.shape.face_r_dim == ckernel::MAX_FACE_R_DIM &&
            DESC.shape.num_faces_r_dim == ckernel::MAX_NUM_FACES_R_DIM &&
            DESC.shape.num_faces_c_dim == ckernel::MAX_NUM_FACES_C_DIM,
        "copy_direct_to_dest: the unpack-to-Dest placer steps whole 32x32 tiles, so it supports only 32x32 tiles. "
        "Use a 32x32 tile, or a 16-bit L1 format (copy_src_to_dest).");
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        DESC.shape, l1_base, static_cast<std::uint32_t>(DESC.format));
    _llk_unpack_configure_unary_<p_unpacr::UNP_A>(DESC.format);
    _llk_unpack_unary_operand_to_dest_init_(ckernel::trisc::BFD_ID_UNP0);
    ckernel::experimental::llk_detail::tdma_guard_set_base<ckernel::experimental::llk_detail::UNP0>(l1_base);
}

/**
 * @brief Unpack L1 tile `l1_tile` (relative to the init's base) straight into Dest tile `dst_index`. Does not borrow
 * Dest: the caller holds one experimental::tile_regs_borrow<MATH, UNPACK> around the whole block.
 */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_unpack_A_to_dest(const std::uint32_t l1_tile, const std::uint32_t dst_index) {
    ckernel::experimental::llk_detail::tdma_guard_note<ckernel::experimental::llk_detail::UNP0>();
    LLK_ASSERT(
        (dst_index <
         ckernel::trisc::
             get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>()),
        "copy: Dest tile exceeds the Dest section");
    _llk_unpack_unary_operand_to_dest_tile_(l1_tile, dst_index);
}
