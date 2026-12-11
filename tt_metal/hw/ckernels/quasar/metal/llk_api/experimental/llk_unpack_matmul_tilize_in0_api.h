// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_assert.h"
#include "llk_unpack_common_api.h"
#include "experimental/llk_unpack_matmul_tilize_in0.h"
#include "api/dataflow/dataflow_buffer.h"

/*************************************************************************
 * LLK UNPACK MATMUL, INPUT 0 TILIZED FROM ROW-MAJOR L1
 *************************************************************************/

// Input 0 (row-major, -> SrcB) is on UNPACKER1's buffer descriptor (BFD_ID_UNP1) and input 1 (tiles, -> SrcA) on
// UNPACKER0's (BFD_ID_UNP0), as llk_unpack_AB_matmul maps them.
//
// Input 0 positions are in L1 rows one tile wide (32 datums) from the start of the ring, the unit of
// llk_unpack_tilize_block; input 1 positions are tile indices from the start of the ring. A position that includes the
// ring cursor (llk_unpack_matmul_tilize_in0_front_row and _in1_front) is taken once and offset for each load, so that a
// walk's loads issue back to back.

namespace llk_unpack_matmul_tilize_in0_detail {
// L1 rows one tile wide in one entry of the operand's ring.
inline std::uint32_t rows_per_entry(const std::uint32_t operand_id, const LocalDFBInterface& intf) {
    const std::uint32_t face_row_16B =  // buffer descriptor granularity, in 16B
        SCALE_DATUM_SIZE(unpack_src_format[operand_id], ckernel::trisc::FACE_C_DIM) >> 4;
    return intf.entry_size / (face_row_16B * get_operand_tensor_shape(operand_id).num_faces_c_dim);
}
}  // namespace llk_unpack_matmul_tilize_in0_detail

/**
 * @brief Initializes the unpackers for a matmul whose input 0 is tilized from row-major L1, one load at a time.
 *
 * Programs both buffer descriptors, disables transpose and writes UNPACKER1's tilize strides. Formats are not changed:
 * reconfigure them for the two operands first if another op ran in between.
 *
 * @param operandA: Input 0 dataflow buffer (row-major, -> SrcB). 32x32 tiles only.
 * @param operandB: Input 1 dataflow buffer (tiles, -> SrcA).
 * @param row_pitch_faces: L1 distance between consecutive rows of input 0, in face rows (16 datums). A ring entry of n
 *        tiles' width has a pitch of 2 * n.
 * @param z_stride_faces: Step of llk_unpack_matmul_tilize_in0_load_in0_z, in face rows (16 datums); 0 steps to the next
 *        tile column.
 * @note Load with @ref llk_unpack_matmul_tilize_in0_load_in0, @ref llk_unpack_matmul_tilize_in0_load_in1 and
 *       @ref llk_unpack_matmul_tilize_in0_load_in0_z; on the math thread, pair with @ref llk_math_matmul_reuse_init.
 */
inline void llk_unpack_matmul_tilize_in0_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t row_pitch_faces,
    const std::uint32_t z_stride_faces = 0) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    const ckernel::TensorShape src_b_shape = get_operand_tensor_shape(operandA_id);

    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(operandA_id);
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(operandB_id);
    _llk_unpack_matmul_tilize_in0_init_(
        src_b_shape, row_pitch_faces, z_stride_faces == 0 ? src_b_shape.num_faces_c_dim : z_stride_faces);
}

/**
 * @brief Initializes the unpackers for a matmul whose input 0 is tilized from row-major L1, a [1, ct_dim] block at a
 * time.
 *
 * As @ref llk_unpack_matmul_tilize_in0_init, then programs the MOP of @ref llk_unpack_matmul_tilize_in0_block.
 *
 * @param operandA: Input 0 dataflow buffer (row-major, -> SrcB). 32x32 tiles only.
 * @param operandB: Input 1 dataflow buffer (tiles, -> SrcA).
 * @param row_pitch_faces: L1 distance between consecutive rows of input 0, in face rows (16 datums).
 * @param ct_dim: Input 1 tiles a block, values = 1 - MOP_LOOP_LEN_MAX
 * @note On the math thread, pair with llk_math_matmul_init with the same ct_dim and rt_dim = 1.
 */
inline void llk_unpack_matmul_tilize_in0_block_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t row_pitch_faces,
    const std::uint32_t ct_dim) {
    llk_unpack_matmul_tilize_in0_init(operandA, operandB, row_pitch_faces);
    _llk_unpack_matmul_tilize_in0_mop_config_(ckernel::trisc::BFD_ID_UNP1, ckernel::trisc::BFD_ID_UNP0, ct_dim);
}

/**
 * @brief Returns the L1 position of an entry of this thread's front op on input 0, in rows one tile wide.
 *
 * @param operandA: Input 0 dataflow buffer.
 * @param entry: Entry of the front op, values = 0 - (the op's entries - 1)
 * @note The front op's entries must have been waited for.
 */
inline std::uint32_t llk_unpack_matmul_tilize_in0_front_row(
    const std::uint32_t operandA, const std::uint32_t entry = 0) {
    const std::uint32_t operand_id = get_operand_id(operandA);
    const LocalDFBInterface& intf = get_local_dfb_interface(operand_id);
    LLK_DFB_ASSERT_MY_CONSUMER(intf, "unpack_matmul_tilize_in0 front_row");
    const std::uint32_t entry_idx = intf.tc_slots[intf.tc_idx].rd_entry_idx + entry * intf.stride_size_tiles;
    return entry_idx * llk_unpack_matmul_tilize_in0_detail::rows_per_entry(operand_id, intf);
}

/**
 * @brief Returns the L1 position of the first entry of this thread's op after the front op on input 0, in rows one
 * tile wide: where popping the front op moves the read cursor, wrapping at the end of the ring.
 *
 * @param operandA: Input 0 dataflow buffer. Its ops must not be split over this thread's tile counters.
 * @param op_entries: Entries of the front op.
 * @note The next op's entries must have been waited for.
 */
inline std::uint32_t llk_unpack_matmul_tilize_in0_next_row(
    const std::uint32_t operandA, const std::uint32_t op_entries = 1) {
    const std::uint32_t operand_id = get_operand_id(operandA);
    const LocalDFBInterface& intf = get_local_dfb_interface(operand_id);
    LLK_DFB_ASSERT_MY_CONSUMER(intf, "unpack_matmul_tilize_in0 next_row");
    LLK_ASSERT(
        (!dfb_op_is_split<dfb::AccessPattern::UNKNOWN, dfb::AccessPattern::UNKNOWN, false>(intf)),
        "unpack_matmul_tilize_in0 next_row: an op split over the tile counters has no single next entry");
    std::uint32_t next_tc = intf.tc_idx + 1u;
    if (next_tc == intf.num_tcs_to_rr) {
        next_tc = 0;
    }
    std::uint32_t entry_idx;
    if (next_tc != intf.tc_idx) {
        entry_idx = intf.tc_slots[next_tc].rd_entry_idx;  // the next op is on the next counter, at its own cursor
    } else {
        const DFBTCSlot& slot = intf.tc_slots[intf.tc_idx];  // the cursor step of dfb_step_slot
        entry_idx = slot.rd_entry_idx + (op_entries - 1u) * intf.stride_size_tiles + intf.jump;
        if (dfb_slot_cursor_offset_units(intf, slot, entry_idx) >= slot.ring_size) {
            entry_idx = slot.base_entry_idx;
        }
    }
    return entry_idx * llk_unpack_matmul_tilize_in0_detail::rows_per_entry(operand_id, intf);
}

/**
 * @brief Returns the tile index of this thread's front tile on input 1, as @ref llk_unpack_matmul_tilize_in0_load_in1
 * takes it.
 *
 * @param operandB: Input 1 dataflow buffer.
 * @note Offset it by tile * get_consumer_stride_tiles() for the front's tile `tile`: the index is not scaled by the
 *       ring's stride.
 */
inline std::uint32_t llk_unpack_matmul_tilize_in0_in1_front(const std::uint32_t operandB) {
    const LocalDFBInterface& intf = get_local_dfb_interface(get_operand_id(operandB));
    LLK_DFB_ASSERT_MY_CONSUMER(intf, "unpack_matmul_tilize_in0 in1_front");
    return intf.tc_slots[intf.tc_idx].rd_entry_idx;
}

/**
 * @brief Unpacks one K step of a [1, ct_dim] block: tile column in0_col of input 0's front entry into SrcB, then
 * ct_dim input 1 tiles from in1_tile on into SrcA.
 *
 * @param operandA: Input 0 dataflow buffer.
 * @param operandB: Input 1 dataflow buffer.
 * @param in0_col: Position from the front entry of input 0, in rows one tile wide (tile column c of an entry is c).
 * @param in1_tile: First input 1 tile from the front, scaled by the ring's stride.
 * @note Call @ref llk_unpack_matmul_tilize_in0_block_init first.
 */
inline void llk_unpack_matmul_tilize_in0_block(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t in0_col,
    const std::uint32_t in1_tile) {
    LLK_TDMA_GUARD_NOTE_TDMA(operandA);  // TEN-4746: real unpack (UNPACR) disarms these dfbs
    LLK_TDMA_GUARD_NOTE_TDMA(operandB);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1,
        operandA,
        "unpack_matmul_tilize_in0 operandA DFB differs from the one llk_unpack_matmul_tilize_in0_init programmed");
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0,
        operandB,
        "unpack_matmul_tilize_in0 operandB DFB differs from the one llk_unpack_matmul_tilize_in0_init programmed");
    _llk_unpack_matmul_tilize_in0_block_(
        get_operand_tensor_shape(get_operand_id(operandA)),
        llk_unpack_matmul_tilize_in0_front_row(operandA) + in0_col,
        llk_unpack_matmul_tilize_in0_in1_front(operandB) + in1_tile);
}

/**
 * @brief Tilizes the input 0 tile at in0_row into SrcB.
 *
 * @param operandA: Input 0 dataflow buffer.
 * @param in0_row: L1 position of the tile from the start of the ring, in rows one tile wide (e.g.
 *        @ref llk_unpack_matmul_tilize_in0_front_row plus the tile's offset in the entry).
 * @note Call @ref llk_unpack_matmul_tilize_in0_init first.
 */
inline void llk_unpack_matmul_tilize_in0_load_in0(const std::uint32_t operandA, const std::uint32_t in0_row) {
    LLK_TDMA_GUARD_NOTE_TDMA(operandA);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1,
        operandA,
        "unpack_matmul_tilize_in0 operandA DFB differs from the one llk_unpack_matmul_tilize_in0_init programmed");
    _llk_unpack_matmul_tilize_in0_load_in0_(
        get_operand_tensor_shape(get_operand_id(operandA)), ckernel::trisc::BFD_ID_UNP1, in0_row);
}

/**
 * @brief Sets the L1 position @ref llk_unpack_matmul_tilize_in0_load_in0_z starts from, without a load.
 *
 * @param operandA: Input 0 dataflow buffer.
 * @param in0_row: L1 position of the walk's first tile from the start of the ring, in rows one tile wide.
 * @note Set it while UNPACKER1's Z counter is at zero: after the init, a load_in0 or a rewinding load_in0_z.
 */
inline void llk_unpack_matmul_tilize_in0_set_in0_row(const std::uint32_t operandA, const std::uint32_t in0_row) {
    _llk_unpack_tilize_set_src_offset_<p_unpacr::UNP_B>(get_operand_tensor_shape(get_operand_id(operandA)), in0_row);
}

/**
 * @brief Tilizes the input 0 tile at UNPACKER1's Z counter into SrcB, then steps the counter one Z stride, or back
 * to the position set last.
 *
 * @param operandA: Input 0 dataflow buffer.
 * @param rewind: True to go back to the position set last after the load, false to step one Z stride.
 * @note Call @ref llk_unpack_matmul_tilize_in0_set_in0_row first.
 */
inline void llk_unpack_matmul_tilize_in0_load_in0_z(const std::uint32_t operandA, const bool rewind) {
    LLK_TDMA_GUARD_NOTE_TDMA(operandA);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1,
        operandA,
        "unpack_matmul_tilize_in0 operandA DFB differs from the one llk_unpack_matmul_tilize_in0_init programmed");
    _llk_unpack_matmul_tilize_in0_load_in0_z_(ckernel::trisc::BFD_ID_UNP1, rewind);
}

/**
 * @brief Unpacks the input 1 tile at in1_tile into SrcA.
 *
 * @param operandB: Input 1 dataflow buffer.
 * @param in1_tile: Tile index from the start of the ring (e.g. @ref llk_unpack_matmul_tilize_in0_in1_front plus the
 *        tile's offset, scaled by the ring's stride).
 * @note Call @ref llk_unpack_matmul_tilize_in0_init first.
 */
inline void llk_unpack_matmul_tilize_in0_load_in1(const std::uint32_t operandB, const std::uint32_t in1_tile) {
    LLK_TDMA_GUARD_NOTE_TDMA(operandB);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0,
        operandB,
        "unpack_matmul_tilize_in0 operandB DFB differs from the one llk_unpack_matmul_tilize_in0_init programmed");
    _llk_unpack_matmul_tilize_in0_load_in1_(ckernel::trisc::BFD_ID_UNP0, in1_tile);
}
