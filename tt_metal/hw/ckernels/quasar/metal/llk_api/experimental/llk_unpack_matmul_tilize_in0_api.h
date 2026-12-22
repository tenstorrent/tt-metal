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
//
// The row of a row broadcast into DEST (llk_math_matmul_reuse_bcast_row) is loaded by input 0's unpacker too, from a
// third, tiled buffer. That buffer has UNPACKER1's second buffer descriptor (llk_unpack_matmul_tilize_in0_bcast_row_init
// programs it once) and input 0 keeps the first, so the rows' loads between
// llk_unpack_matmul_tilize_in0_bcast_row_begin and llk_unpack_matmul_tilize_in0_bcast_row_end and input 0's loads
// around them name each its own descriptor; input 0 is not loaded in between.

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
 * @param operandB: Input 1 dataflow buffer (tiles, -> SrcA). 32x32 tiles only.
 * @param row_pitch_faces: L1 distance between consecutive rows of input 0, in face rows (16 datums). A ring entry of n
 *        tiles' width has a pitch of 2 * n.
 * @note Load with @ref llk_unpack_matmul_tilize_in0_load_in0 and @ref llk_unpack_matmul_tilize_in0_load_in1; on the
 *       math thread, pair with @ref llk_math_matmul_reuse_init.
 */
inline void llk_unpack_matmul_tilize_in0_init(
    const std::uint32_t operandA, const std::uint32_t operandB, const std::uint32_t row_pitch_faces) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    const ckernel::TensorShape src_b_shape = get_operand_tensor_shape(operandA_id);
    const ckernel::TensorShape src_a_shape = get_operand_tensor_shape(operandB_id);

    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(operandA_id);
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(operandB_id);
    _llk_unpack_matmul_tilize_in0_init_(src_b_shape, src_a_shape, row_pitch_faces);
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

/**
 * @brief Clears UNPACKER0's tile, face and row counters for the hand-backs of
 * @ref llk_unpack_matmul_tilize_in0_rewrite_in1, which take them clear.
 *
 * @note Call it before the first hand-back of a walk; the loads of @ref llk_unpack_matmul_tilize_in0_load_in1 leave
 *       the face and row counters as they are. Always inlined: a call compiles to exactly the code of the LLK call
 *       it makes.
 */
TT_ALWAYS_INLINE void llk_unpack_matmul_tilize_in0_rewrite_in1_init() {
    _llk_unpack_matmul_tilize_in0_rewrite_in1_init_();
}

/**
 * @brief Hands the SrcA bank that the math thread released last back to it, with the input 1 tile it holds, by
 * unpacking the first row of that tile into it again.
 *
 * @param operandB: Input 1 dataflow buffer.
 * @param in1_tile: Tile index from the start of the ring of the tile the released bank holds, as
 *        @ref llk_unpack_matmul_tilize_in0_load_in1 took it: the tile must still lie there.
 * @note Call @ref llk_unpack_matmul_tilize_in0_init first, and @ref llk_unpack_matmul_tilize_in0_rewrite_in1_init
 *       before the first hand-back.
 */
inline void llk_unpack_matmul_tilize_in0_rewrite_in1(const std::uint32_t operandB, const std::uint32_t in1_tile) {
    LLK_TDMA_GUARD_NOTE_TDMA(operandB);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0,
        operandB,
        "unpack_matmul_tilize_in0 operandB DFB differs from the one llk_unpack_matmul_tilize_in0_init programmed");
    _llk_unpack_matmul_tilize_in0_rewrite_in1_(ckernel::trisc::BFD_ID_UNP0, in1_tile);
}

/**
 * @brief Gives the tiled buffer whose rows @ref llk_unpack_matmul_tilize_in0_load_bcast_row loads a buffer descriptor
 * of its own.
 *
 * Programs UNPACKER1's second buffer descriptor for the buffer, once: input 0 keeps UNPACKER1's first one, so the
 * loads of the rows and the loads of input 0 follow each other with neither descriptor programmed again.
 *
 * @param operand: Dataflow buffer of the rows (tiles). 32x32 tiles only, in the register format of input 0.
 * @note Call it once, with @ref llk_unpack_matmul_tilize_in0_init in either order.
 */
inline void llk_unpack_matmul_tilize_in0_bcast_row_init(const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    LLK_ASSERT(
        get_operand_tensor_shape(operand_id) == ckernel::DEFAULT_TENSOR_SHAPE,
        "unpack_matmul_tilize_in0 bcast_row supports only 32x32 tiles");
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1_ALT>(operand_id);
}

/**
 * @brief Opens the loads of @ref llk_unpack_matmul_tilize_in0_load_bcast_row of a block.
 *
 * The buffer has its own buffer descriptor since @ref llk_unpack_matmul_tilize_in0_bcast_row_init, so nothing is
 * programmed here: with LLK asserts on, checks that the buffer is the one that init set up.
 *
 * @param operand: Dataflow buffer of the rows (tiles), as passed to @ref llk_unpack_matmul_tilize_in0_bcast_row_init.
 * @note Call @ref llk_unpack_matmul_tilize_in0_bcast_row_end before the next load of input 0.
 */
inline void llk_unpack_matmul_tilize_in0_bcast_row_begin([[maybe_unused]] const std::uint32_t operand) {
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1_ALT,
        operand,
        "unpack_matmul_tilize_in0 bcast_row DFB differs from the one llk_unpack_matmul_tilize_in0_bcast_row_init "
        "programmed");
}

/**
 * @brief Loads the first row of tile tile_index of this thread's front op on the buffer into SrcB, for the row
 * broadcast of @ref llk_math_matmul_reuse_bcast_row.
 *
 * @param operand: Dataflow buffer of the rows (tiles).
 * @param tile_index: Tile of the front op, as llk_unpack_A takes it (scaled by the ring's stride here).
 * @note Between @ref llk_unpack_matmul_tilize_in0_bcast_row_begin and @ref llk_unpack_matmul_tilize_in0_bcast_row_end,
 *       with both source registers released by the product before.
 */
inline void llk_unpack_matmul_tilize_in0_load_bcast_row(const std::uint32_t operand, const std::uint32_t tile_index) {
    LLK_TDMA_GUARD_NOTE_TDMA(operand);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1_ALT,
        operand,
        "unpack_matmul_tilize_in0 bcast_row DFB differs from the one llk_unpack_matmul_tilize_in0_bcast_row_init "
        "programmed");
    const LocalDFBInterface& intf = get_local_dfb_interface(get_operand_id(operand));
    LLK_DFB_ASSERT_MY_CONSUMER(intf, "unpack_matmul_tilize_in0 load_bcast_row");
    const std::uint32_t l1_tile_idx = intf.tc_slots[intf.tc_idx].rd_entry_idx + tile_index * intf.stride_size_tiles;
    _llk_unpack_matmul_tilize_in0_load_bcast_row_<DST_ACCUM_MODE>(ckernel::trisc::BFD_ID_UNP1_ALT, l1_tile_idx);
}

/**
 * @brief Loads the first rows of two tiles of this thread's front op on the buffer into SrcB, one under the other,
 * for the row broadcasts of @ref llk_math_matmul_reuse_bcast_rows_tile.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @param operand: Dataflow buffer of the rows (tiles).
 * @param tile_index_0: Tile of the front op whose first row goes to SrcB row 0 (scaled by the ring's stride here).
 * @param tile_index_1: The same for SrcB row 1.
 * @note After @ref llk_unpack_matmul_tilize_in0_bcast_row_init of the buffer, with both source registers released by
 *       the product before; @ref llk_unpack_matmul_tilize_in0_bcast_row_end before the next load of input 0.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
inline void llk_unpack_matmul_tilize_in0_load_bcast_rows(
    const std::uint32_t operand, const std::uint32_t tile_index_0, const std::uint32_t tile_index_1) {
    LLK_TDMA_GUARD_NOTE_TDMA(operand);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1_ALT,
        operand,
        "unpack_matmul_tilize_in0 bcast_rows DFB differs from the one llk_unpack_matmul_tilize_in0_bcast_row_init "
        "programmed");
    const LocalDFBInterface& intf = get_local_dfb_interface(get_operand_id(operand));
    LLK_DFB_ASSERT_MY_CONSUMER(intf, "unpack_matmul_tilize_in0 load_bcast_rows");
    const std::uint32_t front = intf.tc_slots[intf.tc_idx].rd_entry_idx;
    _llk_unpack_matmul_tilize_in0_load_bcast_rows_<EN_32BIT_DEST>(
        ckernel::trisc::BFD_ID_UNP1_ALT,
        front + tile_index_0 * intf.stride_size_tiles,
        front + tile_index_1 * intf.stride_size_tiles);
}

/**
 * @brief Closes the loads of @ref llk_unpack_matmul_tilize_in0_load_bcast_row of a block, for the loads of input 0
 * that follow.
 *
 * Clears UNPACKER1's counters: all the loads changed of the init. Input 0's buffer descriptor was not touched.
 *
 * @param operandA: Input 0 dataflow buffer (row-major, -> SrcB), as passed to @ref llk_unpack_matmul_tilize_in0_init.
 */
inline void llk_unpack_matmul_tilize_in0_bcast_row_end([[maybe_unused]] const std::uint32_t operandA) {
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1,
        operandA,
        "unpack_matmul_tilize_in0 operandA DFB differs from the one llk_unpack_matmul_tilize_in0_init programmed");
    _llk_unpack_matmul_tilize_in0_bcast_row_done_();
}

/**
 * @brief Closes the loads of a block as the overload that names input 0's buffer does, without its check of that
 * buffer: for a kernel whose input 0 is a region of L1 that no dataflow buffer describes.
 *
 * @note Always inlined: a call compiles to exactly the code of the LLK call it makes.
 */
TT_ALWAYS_INLINE void llk_unpack_matmul_tilize_in0_bcast_row_end() { _llk_unpack_matmul_tilize_in0_bcast_row_done_(); }
