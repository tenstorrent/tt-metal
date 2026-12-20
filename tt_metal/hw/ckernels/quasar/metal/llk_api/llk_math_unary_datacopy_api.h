// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_math_common_api.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_unary_broadcast.h"
#include "llk_math_broadcast_dest.h"
#include "llk_operands.h"

/*************************************************************************
 * LLK ELTWISE UNARY DATACOPY
 *************************************************************************/

/**
 * @brief Initialize eltwise unary datacopy operations
 *
 * Always the SrcA / SrcB path. An unpack-to-dest copy has its own init, llk_math_eltwise_unary_datacopy_to_dest_init,
 * and a broadcast from DEST has llk_math_broadcast_dest_init.
 *
 * @tparam type sets which src register to copy from, values = <A2D, B2D>
 * @tparam EN_32BIT_DEST set if math destination register is set to Float32/Int32 mode
 * @tparam src_b_bcast_type Broadcast mode; non-NONE uses unary-broadcast math init from SrcB with B2D
 * @tparam acc_to_dest Accumulate the broadcast into dest instead of overwriting it; broadcast path only, and must match
 * llk_unpack_A_init
 * @param operand Logical dataflow buffer id for the input operand
 * @note With EN_32BIT_DEST, an Int16 operand cannot take this path, including the B2D broadcast path: the FPU cannot
 *       datacopy Int16 into a 32-bit Dest. Unpack it to Dest instead. The check is LLK_ASSERT-only.
 */
template <
    DataCopyType type,
    bool EN_32BIT_DEST,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en /*maybe_unused*/ = false,
    bool tilize /*maybe_unused*/ = false,
    bool acc_to_dest = false>
inline void llk_math_eltwise_unary_datacopy_init(const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    const std::uint32_t num_faces = get_operand_num_faces(operand_id);
    const std::uint32_t face_r_dim = get_operand_face_r_dim(operand_id);
    const std::uint32_t num_rows = num_faces * face_r_dim;

    const DataFormat srcA_format = static_cast<DataFormat>(get_operand_dst_format(operand_id));
    const DataFormat srcB_format = static_cast<DataFormat>(get_operand_dst_format(operand_id));
    // Int16 is MOV-only, so this 32-bit Dest datacopy writes bad data. Unpack-to-Dest skips it.
    // LLK_ASSERT only: a normal build does not check. ProgramSpec rejects this input.
    if constexpr (EN_32BIT_DEST) {
        LLK_ASSERT(
            srcA_format != DataFormat::Int16,
            "Quasar FPU cannot datacopy Int16 into a 32-bit Dest; unpack this operand to Dest");
    }

    _configure_alu_cfg_<AluCfgType::DEFAULT, EN_32BIT_DEST>(srcA_format, srcB_format);
    if constexpr (src_b_bcast_type == BroadcastType::NONE) {
        static_assert(!acc_to_dest, "acc_to_dest is supported only for unary broadcast");
        _llk_math_eltwise_unary_datacopy_init_<type, EN_32BIT_DEST>(
            num_rows /*num_rows_per_matrix*/, 1 /*num_matrices*/);
    } else {
        static_assert(type == DataCopyType::B2D, "Unary broadcast from SrcB requires B2D");
        _llk_math_eltwise_unary_broadcast_init_<src_b_bcast_type, EN_32BIT_DEST, acc_to_dest>(
            get_operand_tensor_shape(operand), srcB_format);
    }
}

/**
 * @brief Performs an eltwise unary datacopy for a single tile.
 *
 * Always the SrcA / SrcB path. A copy that the unpacker writes straight to DEST needs no math call.
 *
 * @tparam type sets which src register to copy from, values = <A2D, B2D>
 * @tparam EN_32BIT_DEST set if math destination register is set to Float32/Int32 mode
 * @tparam src_b_bcast_type Broadcast mode; non-NONE runs unary-broadcast math from SrcB
 * @param dst_index Tile index into the destination register.
 * @param operand Logical dataflow buffer id for the input operand (unused, kept for the shared call shape).
 */
template <
    DataCopyType type = DataCopyType::A2D,
    bool EN_32BIT_DEST = false,
    BroadcastType src_b_bcast_type = BroadcastType::NONE>
inline void llk_math_eltwise_unary_datacopy(
    const std::uint32_t dst_index, [[maybe_unused]] const std::uint32_t operand) {
    if constexpr (src_b_bcast_type != BroadcastType::NONE) {
        static_assert(type == DataCopyType::B2D, "Unary broadcast from SrcB requires B2D");
        LLK_ASSERT(
            (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()),
            "llk_math_eltwise_unary_datacopy: dst_index exceeds dest capacity");
        _llk_math_eltwise_unary_broadcast_(dst_index);
    } else {
        LLK_ASSERT(
            (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
            "llk_math_eltwise_unary_datacopy: dst_index exceeds dest capacity");
        _llk_math_eltwise_unary_datacopy_(dst_index);
    }
}

/**
 * @brief Performs an eltwise unary datacopy for a block of tiles.
 *
 * Always the SrcA / SrcB path. With a non-NONE `src_b_bcast_type`, runs the unary broadcast per tile.
 *
 * @param start_dst_index Starting tile index in the destination register.
 * @param ntiles Number of tiles to copy to the destination register.
 * @param operand Logical dataflow buffer id for the input operand.
 */
template <
    DataCopyType type = DataCopyType::A2D,
    bool EN_32BIT_DEST = false,
    BroadcastType src_b_bcast_type = BroadcastType::NONE>
inline void llk_math_eltwise_unary_datacopy_block(
    const std::uint32_t start_dst_index, const std::uint32_t ntiles, const std::uint32_t operand) {
    if constexpr (src_b_bcast_type != BroadcastType::NONE) {
        // One per-tile broadcast, pairing the unpack block's per-tile loop.
        for (std::uint32_t dst_index = start_dst_index; dst_index < start_dst_index + ntiles; dst_index++) {
            llk_math_eltwise_unary_datacopy<type, EN_32BIT_DEST, src_b_bcast_type>(dst_index, operand);
        }
    } else {
        LLK_ASSERT(
            (start_dst_index + ntiles <= get_dest_max_tiles<DST_SYNC_MODE, EN_32BIT_DEST>()),
            "llk_math_eltwise_unary_datacopy_block: dst range exceeds dest capacity");
        for (std::uint32_t dst_index = start_dst_index; dst_index < start_dst_index + ntiles; dst_index++) {
            _llk_math_eltwise_unary_datacopy_(dst_index);
        }
    }
}

/**
 * @brief Math init for an explicit unpack-to-dest copy (no broadcast, no transpose). Only programs the ALU format
 * state; the unpacker writes Dest under a loan, so math has no MOP. Pair with llk_unpack_A_to_dest_init.
 *
 * @tparam EN_32BIT_DEST set if math destination register is set to Float32/Int32 mode
 * @param operand Logical dataflow buffer id for the input operand
 */
template <bool EN_32BIT_DEST>
inline void llk_math_eltwise_unary_datacopy_to_dest_init(const std::uint32_t operand) {
    LLK_ASSERT(
        operand_fits_unpack_to_dest<false>(get_operand_id(operand)),
        "llk_math_eltwise_unary_datacopy_to_dest_init: operand width does not match the DEST width");
    const DataFormat format = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(operand)));
    _configure_alu_cfg_<AluCfgType::DEFAULT, EN_32BIT_DEST>(format, format);
}

/**
 * @brief Initializes broadcast in place on Dest (math only, no unpack of its own).
 *
 * The tile must already be in Dest, put there by an explicit unpack to dest (llk_unpack_A_to_dest*) under a Dest
 * borrow that was returned before llk_math_broadcast_dest runs. Math reads the source rows with MOVD2B and writes the
 * broadcast tile back with MOVB2D, with mov-ops ALU format state.
 *
 * @tparam src_b_bcast_type Broadcast mode, values = <ROW, COL, SCALAR>
 * @tparam EN_32BIT_DEST set if math destination register is set to Float32/Int32 mode
 * @param operand Logical dataflow buffer id the tile was unpacked from (supplies format and tile shape)
 * @note The MOVD2B stalls on SrcB valid, so the unpack thread must issue one llk_unpack_set_srcb_dummy_valid per tile.
 */
template <BroadcastType src_b_bcast_type, bool EN_32BIT_DEST>
inline void llk_math_broadcast_dest_init(const std::uint32_t operand) {
    static_assert(src_b_bcast_type != BroadcastType::NONE, "llk_math_broadcast_dest_init: broadcast type is NONE");
    const std::uint32_t operand_id = get_operand_id(operand);
    LLK_ASSERT(
        operand_fits_unpack_to_dest<true>(operand_id),
        "llk_math_broadcast_dest_init: operand width does not match the DEST width, it cannot be broadcast from DEST");
    const DataFormat format = static_cast<DataFormat>(get_operand_dst_format(operand_id));
    _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, EN_32BIT_DEST>(format, format);
    _llk_math_broadcast_dest_init_<src_b_bcast_type, EN_32BIT_DEST>(get_operand_tensor_shape(operand_id));
}

/** @brief Broadcasts the tile at DEST tile dst_index in place. Needs llk_math_broadcast_dest_init. */
inline void llk_math_broadcast_dest(const std::uint32_t dst_index) {
    LLK_ASSERT(
        (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()),
        "llk_math_broadcast_dest: dst_index exceeds dest capacity");
    _llk_math_broadcast_dest_(dst_index);
}

/** @brief Broadcasts `ntiles` consecutive DEST tiles in place, one per-tile broadcast each. */
inline void llk_math_broadcast_dest_block(const std::uint32_t start_dst_index, const std::uint32_t ntiles) {
    for (std::uint32_t dst_index = start_dst_index; dst_index < start_dst_index + ntiles; dst_index++) {
        llk_math_broadcast_dest(dst_index);
    }
}

template <BroadcastType src_b_bcast_type /*maybe_unused*/ = BroadcastType::NONE>
inline void llk_math_eltwise_unary_datacopy_uninit() {}
