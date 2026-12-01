// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "ckernel_buf_desc.h"
#include "llk_unpack_common_api.h"
#include "llk_unpack_unary_broadcast_operands.h"
#include "llk_unpack_unary_broadcast_operands_to_dest.h"
#include "llk_unpack_unary_operand.h"
#include "llk_unpack_unary_operand_to_dest.h"
#include "tensor_shape.h"

/*************************************************************************
 * LLK UNPACK A
 *************************************************************************/

/**
 * @brief TDMA engine the unpack_A paths program, the unpacker the operand is routed to.
 *
 * UNP_A / UNP_DEST map to Unp0, UNP_B maps to Unp1. The plain unary path always drives UNP_A.
 * Broadcast drives UNP_B unless the operand is routed to DEST. Dest-reuse takes
 * its L1 operand into whichever source register DEST does not occupy, so DEST_TO_SRCA drives UNP_B and
 * DEST_TO_SRCB drives UNP_A.
 *
 * @tparam BType: Broadcast type
 * @tparam binary_reuse_dest: Dest reuse mode
 * @tparam unpack_to_dest: When true, the operand is routed through UNP_DEST
 * @return The fixed BFD id (BFD_ID_UNP0 or BFD_ID_UNP1) of the engine the unpack_A paths program
 */
template <BroadcastType BType, EltwiseBinaryReuseDestType binary_reuse_dest, bool unpack_to_dest>
inline constexpr std::uint8_t unpack_a_bfd_id() {
    if constexpr (binary_reuse_dest != EltwiseBinaryReuseDestType::NONE) {
        return binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA ? ckernel::trisc::BFD_ID_UNP1
                                                                             : ckernel::trisc::BFD_ID_UNP0;
    } else if constexpr (BType == BroadcastType::NONE) {
        return ckernel::trisc::BFD_ID_UNP0;
    } else {
        return unpack_to_dest ? ckernel::trisc::BFD_ID_UNP0 : ckernel::trisc::BFD_ID_UNP1;
    }
}

/**
 * @brief Initialize the unpacker to unpack an operand straight into DEST, plain or as a broadcast from DEST.
 *
 * Transpose is not supported on UNP_DEST. The operand width must match the DEST width. The caller borrows the section
 * with tile_regs_borrow and returns it with tile_regs_return after the copies finish.
 *
 * @tparam BType: Broadcast type; BroadcastType::NONE selects the plain copy
 * @param operand: The input operand logical dataflow buffer / CB id
 */
template <BroadcastType BType = BroadcastType::NONE>
inline void llk_unpack_A_to_dest_init(const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(operand_id);
    LLK_ASSERT(
        operand_fits_unpack_to_dest(operand_id), "Quasar unpack-to-dest operand width must match the DEST width");

    constexpr std::uint8_t bfd_id = unpack_a_bfd_id<BType, EltwiseBinaryReuseDestType::NONE, true>();
    llk_unpack_program_bfd<bfd_id>(operand_id);

    if constexpr (BType == BroadcastType::NONE) {
        // Tiny tiles land at the DEST layout the pack side reads (_llk_unpack_to_dest_tile_rows_).
        _llk_unpack_unary_operand_to_dest_init_(bfd_id, tensor_shape);
    } else {
        LLK_ASSERT(
            tensor_shape.face_r_dim == MAX_FACE_R_DIM && tensor_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM &&
                tensor_shape.num_faces_c_dim == MAX_NUM_FACES_C_DIM,
            "Unary broadcast currently only supports 32x32 tiles (face_r_dim=16, 2x2 faces)");
        _llk_unpack_unary_broadcast_operands_to_dest_init_<BType>(bfd_id);
    }
}

/**
 * @brief Initialize unpacker for unary / unary-broadcast / binary-dest-reuse paths.
 *
 * Overload matching Blackhole/Wormhole API signature `(transpose_of_faces, within_face_16x16_transpose, operand)`.
 *
 * When `binary_reuse_dest != NONE`, uses the binary path that reuses DEST, with UNP_A and default tile and face counts.
 * Otherwise, uses the unary path with or without broadcast into SrcA / SrcB. `unpack_to_dest` is the legacy
 * kernel-wide route: when true, operands that fit DEST go to llk_unpack_A_to_dest_init instead. Prefer calling that
 * directly.
 *
 * @tparam BType: Broadcast type; BroadcastType::NONE selects the plain unary path
 * @tparam acc_to_dest: On the broadcast path, zero SrcA per tile so math can accumulate the broadcast into dest; must
 * match llk_math_eltwise_unary_datacopy_init. Rejected on the dest-reuse path and ignored on the plain unary path
 * @tparam binary_reuse_dest: Dest reuse mode; when not NONE, selects the dest-reuse sub-path
 * @tparam unpack_to_dest: Legacy route flag, see above
 * @param transpose_of_faces: Non-zero enables transpose of 16x16 faces (unary/broadcast NONE path only)
 * @param within_face_16x16_transpose: Unused on Quasar. Kept for API compatibility with other architectures.
 * @param operand: The input operand logical dataflow buffer / CB id
 */
template <
    BroadcastType BType = BroadcastType::NONE,
    bool acc_to_dest = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest = false>
inline void llk_unpack_A_init(
    const std::uint32_t transpose_of_faces,
    const std::uint32_t within_face_16x16_transpose,
    const std::uint32_t operand) {
    static_assert(
        !(unpack_to_dest && binary_reuse_dest != EltwiseBinaryReuseDestType::NONE),
        "unpack_to_dest is not yet supported on Quasar");
    static_assert(!(unpack_to_dest && acc_to_dest), "acc_to_dest is not supported when unpacking to dest");
    if constexpr (unpack_to_dest) {
        if (operand_fits_unpack_to_dest(get_operand_id(operand))) {
            llk_unpack_A_to_dest_init<BType>(operand);
            return;
        }
    }
    const std::uint32_t operand_id = get_operand_id(operand);
    [[maybe_unused]] const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(operand_id);

    constexpr std::uint8_t bfd_id = unpack_a_bfd_id<BType, binary_reuse_dest, false>();
    llk_unpack_program_bfd<bfd_id>(operand_id);

    if constexpr (binary_reuse_dest != EltwiseBinaryReuseDestType::NONE) {
        static_assert(acc_to_dest == false, "acc_to_dest is not supported with dest reuse on Quasar");
        static_assert(BType == BroadcastType::NONE, "On Quasar, only BroadcastType::NONE is supported for dest reuse");

        // For Quasar, the unp_sel field is ignored if binary_reuse_dest != EltwiseBinaryReuseDestType::NONE
        // CB_UNP in the reuse-dest MOP is UNP_B for DEST_TO_SRCA, UNP_A otherwise — unpack_a_bfd_id
        // picks Unp1/Unp0 accordingly.
        _llk_unpack_unary_operand_init_<
            p_unpacr::UNP_A,
            false /* TRANSPOSE_EN */,
            false /* IS_32b_DEST_EN */,
            binary_reuse_dest>(bfd_id, tensor_shape, 1);
    } else if constexpr (BType == BroadcastType::NONE) {
        LLK_ASSERT(
            transpose_of_faces == within_face_16x16_transpose,
            "Quasar unpack unary supports only full transpose (transpose_of_faces and within_face_16x16_transpose "
            "must match)");
        if (transpose_of_faces && within_face_16x16_transpose) {
            _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, true, DST_ACCUM_MODE, binary_reuse_dest>(
                bfd_id, tensor_shape, 1);
        } else {
            _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, false, DST_ACCUM_MODE, binary_reuse_dest>(
                bfd_id, tensor_shape, 1);
        }
    } else {
        // Unlike the unary path above, the broadcast LLK takes no TensorShape, so it does not scale
        // its L1 tile index by the face count. Full-tile only until it is converted (tt-metal #47597).
        LLK_ASSERT(
            tensor_shape.face_r_dim == MAX_FACE_R_DIM && tensor_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM &&
                tensor_shape.num_faces_c_dim == MAX_NUM_FACES_C_DIM,
            "Unary broadcast currently only supports 32x32 tiles (face_r_dim=16, 2x2 faces)");
        _llk_unpack_unary_broadcast_operands_init_<p_unpacr::UNP_B, BType, DST_ACCUM_MODE, acc_to_dest>(
            bfd_id, 1 /*num_tiles*/);
    }
}

/**
 * @brief Unpacks a single operand straight into DEST, plain or as a broadcast from DEST.
 *
 * The unpacker handshakes nothing itself: the caller must use tile_regs_borrow and tile_regs_return to borrow the
 * lender's section, and all copies within that loan use the same section base.
 *
 * @tparam BType: Broadcast type; BroadcastType::NONE selects the plain copy
 * @param operand: The logical dataflow buffer id
 * @param tile_index: The index in the input CB to read from
 * @param dst_tile_index: Destination tile index relative to the current section base. Must be below the section
 * capacity for the sync mode and Dest width, as checked with get_dest_max_tiles.
 */
template <BroadcastType BType = BroadcastType::NONE>
inline void llk_unpack_A_to_dest(
    const std::uint32_t operand, const std::uint32_t tile_index, const std::uint32_t dst_tile_index = 0) {
    LLK_TDMA_GUARD_NOTE_TDMA(operand);  // TEN-4746: real unpack (UNPACR) disarms this dfb
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        (unpack_a_bfd_id<BType, EltwiseBinaryReuseDestType::NONE, true>()),
        operand,
        "unpack_A_to_dest operand DFB differs from the one llk_unpack_A_to_dest_init programmed");

    WAYPOINT("UPAW");
    const std::uint32_t operand_id = get_operand_id(operand);
    const LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(operand_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface, "unpack_A_to_dest");
    // Consecutive tiles of a batch are stride_size_tiles entries apart, as on the pack side (#56194).
    const std::uint32_t l1_tile_idx = local_dfb_interface.tc_slots[local_dfb_interface.tc_idx].rd_entry_idx +
                                      tile_index * local_dfb_interface.stride_size_tiles;

    if constexpr (BType == BroadcastType::NONE) {
        const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(operand_id);
        // The unpacker places the tile itself, so the DEST index is checked here against the section capacity for
        // this sync mode, DEST width and tile shape (4 32x32 tiles for SyncHalf with a 32-bit DEST, 8 16x32 ones):
        // an out-of-range index would land in the other bank while pack may still be draining it.
        constexpr std::uint32_t dest_section_rows =
            ckernel::trisc::get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, ckernel::trisc::DstTileShape::Tile32x32>()
            << ckernel::trisc::get_dest_tile_size_log2(ckernel::trisc::DstTileShape::Tile32x32);
        LLK_ASSERT(
            dst_tile_index < dest_section_rows / _llk_unpack_to_dest_tile_rows_(tensor_shape),
            "unpack-to-dest: dst_tile_index exceeds the DEST section capacity for this sync mode, DEST width and "
            "tile shape");
        _llk_unpack_unary_operand_to_dest_tile_(l1_tile_idx, dst_tile_index, tensor_shape);
    } else {
        constexpr std::uint32_t dest_section_tiles = ckernel::trisc::
            get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, ckernel::trisc::DstTileShape::Tile32x32>();
        LLK_ASSERT(
            dst_tile_index < dest_section_tiles,
            "unpack-to-dest broadcast: dst_tile_index exceeds the DEST section capacity for this sync mode and DEST "
            "width");
        _llk_unpack_unary_broadcast_operands_to_dest_tile_(l1_tile_idx, dst_tile_index);
        llk_unpack_set_srcb_dummy_valid();
    }
    WAYPOINT("UPAD");
}

/**
 * @brief Unpacks a single operand for unary and unary-broadcast paths.
 *
 * Unpacks into SrcA (SrcB with broadcast). `unpack_to_dest` is the legacy kernel-wide route: when true, operands that
 * fit DEST go to llk_unpack_A_to_dest instead. Prefer calling that directly.
 *
 * @tparam BType: Broadcast type; BroadcastType::NONE selects the plain unary path
 * @tparam acc_to_dest: Ignored at execute; selected by llk_unpack_A_init, which must use the same value
 * @tparam binary_reuse_dest: Dest reuse mode (unary path only)
 * @tparam unpack_to_dest: Legacy route flag, see above
 * @param operand: The logical dataflow buffer id
 * @param tile_index: The index in the input CB to read from
 * @param dst_tile_index: Used only on the unpack-to-dest route, see llk_unpack_A_to_dest.
 */
template <
    BroadcastType BType = BroadcastType::NONE,
    bool acc_to_dest /*maybe_unused*/ = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest = false>
inline void llk_unpack_A(
    const std::uint32_t operand, const std::uint32_t tile_index, const std::uint32_t dst_tile_index = 0) {
    if constexpr (unpack_to_dest) {
        if (operand_fits_unpack_to_dest(get_operand_id(operand))) {
            llk_unpack_A_to_dest<BType>(operand, tile_index, dst_tile_index);
            return;
        }
    }
    LLK_TDMA_GUARD_NOTE_TDMA(operand);  // TEN-4746: real unpack (UNPACR) disarms this dfb
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        (unpack_a_bfd_id<BType, binary_reuse_dest, false>()),
        operand,
        "unpack_A operand DFB differs from the one llk_unpack_A_init programmed");

    WAYPOINT("UPAW");
    const std::uint32_t operand_id = get_operand_id(operand);
    const LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(operand_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface, "unpack_A");
    // Consecutive tiles of a batch are stride_size_tiles entries apart, as on the pack side (#56194).
    const std::uint32_t l1_tile_idx = local_dfb_interface.tc_slots[local_dfb_interface.tc_idx].rd_entry_idx +
                                      tile_index * local_dfb_interface.stride_size_tiles;

    if constexpr (BType == BroadcastType::NONE) {
        _llk_unpack_unary_operand_<p_unpacr::UNP_A, binary_reuse_dest>(
            l1_tile_idx, get_operand_tensor_shape(operand_id));
    } else {
        _llk_unpack_unary_broadcast_operands_<p_unpacr::UNP_B>(l1_tile_idx);
    }
    WAYPOINT("UPAD");
}

/**
 * @brief Unpacks a block of tiles straight into DEST, plain or as a broadcast from DEST.
 *
 * The tiles land at DEST tiles [start_dst_tile_index, start_dst_tile_index + ntiles) of the current section with no
 * handshake of their own, see llk_unpack_A_to_dest. Broadcast unpacks tile by tile.
 *
 * @tparam BType: Broadcast type; BroadcastType::NONE selects the plain copy
 * @param operand: The logical dataflow buffer id
 * @param start_tile_index: The starting tile index within the input buffer
 * @param ntiles: The number of consecutive tiles to unpack; start_dst_tile_index + ntiles must not exceed the section
 * capacity for the sync mode and DEST width (get_dest_max_tiles, asserted).
 * @param start_dst_tile_index: DEST tile index of the first tile, relative to the current section base.
 */
// TODO: AM; Optimize block calls by using ntiles per unpack, issue #40798
template <BroadcastType BType = BroadcastType::NONE>
inline void llk_unpack_A_to_dest_block(
    const std::uint32_t operand,
    const std::uint32_t start_tile_index,
    const std::uint32_t ntiles,
    const std::uint32_t start_dst_tile_index = 0) {
    LLK_TDMA_GUARD_NOTE_TDMA(operand);  // TEN-4746: real unpack (UNPACR) disarms this dfb
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        (unpack_a_bfd_id<BType, EltwiseBinaryReuseDestType::NONE, true>()),
        operand,
        "unpack_A_to_dest_block operand DFB differs from the one llk_unpack_A_to_dest_init programmed");

    const std::uint32_t operand_id = get_operand_id(operand);
    const LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(operand_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface, "unpack_A_to_dest_block");
    const std::uint32_t rd_entry_idx = local_dfb_interface.tc_slots[local_dfb_interface.tc_idx].rd_entry_idx;
    const std::uint32_t stride_size_tiles = local_dfb_interface.stride_size_tiles;
    if constexpr (BType == BroadcastType::NONE) {
        WAYPOINT("UPAW");
        const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(operand_id);
        // The block stays inside the current DEST section, so its last tile is checked against the section capacity
        // for the tile shape, see llk_unpack_A_to_dest.
        constexpr std::uint32_t dest_section_rows =
            ckernel::trisc::get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, ckernel::trisc::DstTileShape::Tile32x32>()
            << ckernel::trisc::get_dest_tile_size_log2(ckernel::trisc::DstTileShape::Tile32x32);
        const std::uint32_t dest_section_tiles = dest_section_rows / _llk_unpack_to_dest_tile_rows_(tensor_shape);
        LLK_ASSERT(
            start_dst_tile_index < dest_section_tiles && ntiles <= dest_section_tiles - start_dst_tile_index,
            "unpack-to-dest: start_dst_tile_index + ntiles exceeds the DEST section capacity for this sync mode, DEST "
            "width and tile shape");
        // Consecutive tiles of a batch are stride_size_tiles entries apart, as on the pack side (#56194), so the block
        // primitive is given the stride and places each tile at its own L1 index.
        _llk_unpack_unary_operand_to_dest_block_(
            rd_entry_idx + start_tile_index * stride_size_tiles,
            start_dst_tile_index,
            ntiles,
            stride_size_tiles,
            tensor_shape);
        WAYPOINT("UPAD");
    } else {
        constexpr std::uint32_t dest_section_tiles = ckernel::trisc::
            get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, ckernel::trisc::DstTileShape::Tile32x32>();
        for (std::uint32_t tile_index = start_tile_index; tile_index < start_tile_index + ntiles; tile_index++) {
            WAYPOINT("UPAW");
            const std::uint32_t dst_tile_index = start_dst_tile_index + (tile_index - start_tile_index);
            LLK_ASSERT(
                dst_tile_index < dest_section_tiles,
                "unpack-to-dest broadcast: start_dst_tile_index + ntiles exceeds the DEST section capacity for "
                "this sync mode and DEST width");
            _llk_unpack_unary_broadcast_operands_to_dest_tile_(
                rd_entry_idx + tile_index * stride_size_tiles, dst_tile_index);
            llk_unpack_set_srcb_dummy_valid();
            WAYPOINT("UPAD");
        }
    }
}

/**
 * @brief Unpacks a block of tiles for unary and unary-broadcast paths.
 *
 * Unpacks tile by tile into SrcA (SrcB with broadcast). `unpack_to_dest` is the legacy kernel-wide route: when true,
 * operands that fit DEST go to llk_unpack_A_to_dest_block instead. Prefer calling that directly.
 *
 * @tparam BType: Broadcast type; BroadcastType::NONE selects the plain unary path
 * @tparam acc_to_dest: Ignored at execute; selected by llk_unpack_A_init, which must use the same value
 * @tparam binary_reuse_dest: Dest reuse mode (unary path only)
 * @tparam unpack_to_dest: Legacy route flag, see above
 * @param operand: The logical dataflow buffer id
 * @param start_tile_index: The starting tile index within the input buffer
 * @param ntiles: The number of consecutive tiles to unpack
 * @param start_dst_tile_index: Used only on the unpack-to-dest route, see llk_unpack_A_to_dest_block.
 */
// TODO: AM; Optimize block calls by using ntiles per unpack, issue #40798
template <
    BroadcastType BType = BroadcastType::NONE,
    bool acc_to_dest /*maybe_unused*/ = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest = false>
inline void llk_unpack_A_block(
    const std::uint32_t operand,
    const std::uint32_t start_tile_index,
    const std::uint32_t ntiles,
    const std::uint32_t start_dst_tile_index = 0) {
    if constexpr (unpack_to_dest) {
        if (operand_fits_unpack_to_dest(get_operand_id(operand))) {
            llk_unpack_A_to_dest_block<BType>(operand, start_tile_index, ntiles, start_dst_tile_index);
            return;
        }
    }
    LLK_TDMA_GUARD_NOTE_TDMA(operand);  // TEN-4746: real unpack (UNPACR) disarms this dfb
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        (unpack_a_bfd_id<BType, binary_reuse_dest, false>()),
        operand,
        "unpack_A_block operand DFB differs from the one llk_unpack_A_init programmed");

    const std::uint32_t operand_id = get_operand_id(operand);
    const LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(operand_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface, "unpack_A_block");
    const std::uint32_t rd_entry_idx = local_dfb_interface.tc_slots[local_dfb_interface.tc_idx].rd_entry_idx;
    const std::uint32_t stride_size_tiles = local_dfb_interface.stride_size_tiles;
    [[maybe_unused]] const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(operand_id);
    for (std::uint32_t tile_index = start_tile_index; tile_index < start_tile_index + ntiles; tile_index++) {
        WAYPOINT("UPAW");
        // Consecutive tiles of a batch are stride_size_tiles entries apart, as on the pack side (#56194).
        const std::uint32_t l1_tile_idx = rd_entry_idx + tile_index * stride_size_tiles;
        if constexpr (BType == BroadcastType::NONE) {
            _llk_unpack_unary_operand_<p_unpacr::UNP_A, binary_reuse_dest>(l1_tile_idx, tensor_shape);
        } else {
            _llk_unpack_unary_broadcast_operands_<p_unpacr::UNP_B>(l1_tile_idx);
        }
        WAYPOINT("UPAD");
    }
}

/**
 * @brief Toggle the unpacker engine to order a POP after its WAIT: STALLWAIT on SrcA-clear then an
 *        UNP_NOP-type UNPACR_NOP (no CB read, no DEST write, no pop). Reads nothing from L1.
 *
 * Call between llk_wait_tiles and llk_pop_tiles on a buffer that is being drained (by llk_pop_tiles) but
 * whose data is not needed. Unlike the WH/BH version -- a debug-only SrcA flush with no ordering role --
 * this is a required Quasar primitive: the UNPACR_NOP is a real unpacker TDMA that orders the POP_TILES
 * after its WAIT_TILES on dfb_id (TEN-4746 / #48552). Because it reads nothing, PACKER_L1_ACC is
 * undisturbed. The NOP is a pure delay and leaves SrcA alone; nothing here clears it.
 *
 * @param dfb_id  The dataflow buffer whose WAIT/POP this orders. Disarms the TEN-4746 tile-counter guard
 *                that llk_wait_tiles armed for it (llk_pop_tiles asserts the buffer was disarmed).
 */
inline void llk_unpack_dummy(const std::uint32_t dfb_id) {
    TTI_STALLWAIT(p_stall::STALL_UNPACK, 0, 0, p_stall::SRCA_CLR);
    TTI_UNPACR_NOP(p_unpacr::UNP_A, 0, 0, 0, p_unpacr::UNP_CLRSRC_ZERO, p_unpacr::UNP_NOP);
    LLK_TDMA_GUARD_NOTE_TDMA(dfb_id);  // TEN-4746: UNPACR_NOP orders POP after WAIT -> disarm this dfb
}

template <BroadcastType BType = BroadcastType::NONE>
inline void llk_unpack_A_uninit() {}
