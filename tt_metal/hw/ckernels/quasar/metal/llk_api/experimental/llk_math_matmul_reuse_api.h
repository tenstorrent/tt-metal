// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_assert.h"
#include "llk_math_common_api.h"
#include "experimental/llk_math_dest_section_post.h"
#include "experimental/llk_math_matmul_reuse.h"

/*************************************************************************
 * LLK MATMUL, ONE SOURCE REGISTER RELEASED A PRODUCT
 *************************************************************************/

/**
 * @brief Initializes a single-tile matmul of Input 0 * Input 1 -> SrcB * SrcA whose products release the source
 * registers one at a time.
 *
 * Configures the ALU data formats as llk_math_matmul_init does, then programs the matmul with a closing MVMUL that
 * keeps both source registers.
 *
 * @tparam math_fidelity: 0 = LoFi, 2 = HiFi2, 3 = HiFi3, 4 = HiFi4 - controls precision of multiplication when
 * math is in Fp32 format
 * @param operandA: Logical dataflow buffer identifier for input 0 (-> SrcB)
 * @param operandB: Logical dataflow buffer identifier for input 1 (-> SrcA)
 * @note MxFp4 operands are not supported (matmul runs them in the 2x formats).
 * @note @ref llk_math_matmul_reuse_tile runs one product.
 */
template <ckernel::MathFidelity math_fidelity>
inline void llk_math_matmul_reuse_init(const std::uint32_t operandA, const std::uint32_t operandB) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    LLK_ASSERT(
        static_cast<DataFormat>(get_operand_src_format(operandA_id)) != DataFormat::MxFp4 &&
            static_cast<DataFormat>(get_operand_src_format(operandB_id)) != DataFormat::MxFp4,
        "llk_math_matmul_reuse_init: MxFp4 operands run matmul in 2x formats, which it does not support");
    const DataFormat srcB_format = static_cast<DataFormat>(get_operand_dst_format(operandA_id));
    const DataFormat srcA_format = static_cast<DataFormat>(get_operand_dst_format(operandB_id));
    LLK_ASSERT(
        !is_2x_format(srcA_format) && !is_2x_format(srcB_format),
        "llk_math_matmul_reuse_init: 2x source formats are not supported");

    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(srcA_format, srcB_format);
    _llk_math_matmul_reuse_init_<math_fidelity>(
        srcA_format, srcB_format, get_operand_tensor_shape(operandA_id), get_operand_tensor_shape(operandB_id));
}

/**
 * @brief Multiplies the tiles in SrcB and SrcA into DEST tile dst_index, then releases the source registers in
 * clear_src.
 *
 * @param dst_index: Tile index into the destination register
 * @param clear_src: Source registers to release, values = <p_setrwc::CLR_A (input 1) / CLR_B (input 0) / CLR_AB>
 * @note Call @ref llk_math_matmul_reuse_init first.
 */
inline void llk_math_matmul_reuse_tile(const std::uint32_t dst_index, const std::uint32_t clear_src) {
    LLK_ASSERT(
        (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_matmul_reuse_tile: dst_index exceeds dest capacity");
    _llk_math_matmul_reuse_tile_(dst_index, clear_src);
}

// The wrappers of the block calls below, and of the row broadcast by two rows, are always inlined: a call compiles to
// exactly the code of the LLK call it makes.

namespace llk_math_matmul_reuse_api_detail {
// The Dest rows of a 32x32 tile: the step of a block's Dest row.
constexpr std::uint32_t dest_tile_rows = ckernel::trisc::NUM_FACES * ckernel::trisc::FACE_R_DIM;

// Whether dest_row is the first Dest row of a tile of Dest, counted from the Dest section base.
constexpr bool is_dest_tile_row(const std::uint32_t dest_row) {
    return dest_row < ckernel::trisc::DEST_REGISTER_FULL_SIZE && dest_row % dest_tile_rows == 0;
}
}  // namespace llk_math_matmul_reuse_api_detail

/**
 * @brief Programs the block-closing address modifier of @ref llk_math_matmul_reuse_next_tile for blocks at the first
 * tiles of the DEST section: the last product of a block takes the Dest counter back to the section's first tile.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @note Call it once, after @ref llk_math_matmul_reuse_init.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_block_init() {
    _llk_math_matmul_reuse_block_init_<EN_32BIT_DEST>();
}

/**
 * @brief Programs the block-closing address modifier of @ref llk_math_matmul_reuse_next_tile for blocks that start at
 * any DEST tile: the last product of a block of block_tiles tiles takes the Dest counter back to the block's first
 * tile, where @ref llk_math_matmul_reuse_block_at pointed it.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @param block_tiles: DEST tiles of a block, at least 1
 * @note Call it after @ref llk_math_matmul_reuse_init, instead of @ref llk_math_matmul_reuse_block_init (the two
 *       program the same modifier), and again where the blocks' size changes.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_block_rel_init(const std::uint32_t block_tiles) {
    LLK_ASSERT(
        (block_tiles >= 1 && block_tiles <= get_dest_max_tiles<DST_SYNC_MODE, EN_32BIT_DEST>()),
        "llk_math_matmul_reuse_block_rel_init: a block exceeds dest capacity");
    _llk_math_matmul_reuse_block_rel_init_<EN_32BIT_DEST>(block_tiles);
}

/**
 * @brief Points the Dest counter at Dest row dest_row: the first tile of the block that the next products of
 * @ref llk_math_matmul_reuse_next_tile, or the next copies of @ref llk_math_matmul_reuse_bcast_rows_tile, run into.
 *
 * @param dest_row: Dest row of the block's first tile, counted from the Dest section base, values = 0 - 1023 in steps
 *        of a tile's rows
 * @note With @ref llk_math_matmul_reuse_block_rel_init.
 */
TT_ALWAYS_INLINE void llk_math_matmul_reuse_block_at(const std::uint32_t dest_row) {
    LLK_ASSERT(
        llk_math_matmul_reuse_api_detail::is_dest_tile_row(dest_row),
        "llk_math_matmul_reuse_block_at: dest_row is not the first row of a dest tile");
    _llk_math_matmul_reuse_block_at_(dest_row);
}

/**
 * @brief Hands the DEST section that the blocks lie in over to the pack thread and leaves the Dest section base where
 * it is: for a kernel that points the Dest counter at its sections itself, the halves of DEST in turn from the first
 * (@ref llk_math_matmul_reuse_block_at with Dest rows of the whole of DEST).
 *
 * The post waits for the math unit to have run the thread's instructions issued before it, so the section's last
 * results are written when the pack thread learns of it.
 *
 * @note In the place of llk_math_dest_section_done, which also moves the Dest section base to the other half. The next
 *       section is taken with llk_math_wait_for_dest_available as before, and the pack thread waits for a section and
 *       releases it as before: the packer moves from half to half by itself.
 */
TT_ALWAYS_INLINE void llk_math_matmul_reuse_block_commit() { _llk_math_dest_section_post_<true /*DRAIN*/>(); }

/**
 * @brief Multiplies the tiles in SrcB and SrcA into the DEST tile the Dest counter stands at, releases the source
 * registers in clear_src and moves the Dest counter on: to the next DEST tile, or with block_done back to the block's
 * first tile.
 *
 * @tparam math_fidelity: 0 = LoFi, 2 = HiFi2, 3 = HiFi3, 4 = HiFi4, as passed to @ref llk_math_matmul_reuse_init
 * @param operandA: Logical dataflow buffer identifier for input 0 (-> SrcB), as passed to
 *        @ref llk_math_matmul_reuse_init: the product's phases follow from its register format
 * @param operandB: Logical dataflow buffer identifier for input 1 (-> SrcA), likewise
 * @param clear_src: Source registers to release, values = <p_setrwc::CLR_A (input 1) / CLR_B (input 0) / CLR_AB>
 * @param block_done: The product is the last of its block.
 * @note Call @ref llk_math_matmul_reuse_init and one of @ref llk_math_matmul_reuse_block_init and
 *       @ref llk_math_matmul_reuse_block_rel_init first.
 */
template <ckernel::MathFidelity math_fidelity>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_next_tile(
    const std::uint32_t operandA, const std::uint32_t operandB, const std::uint32_t clear_src, const bool block_done) {
    const DataFormat srcB_format = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(operandA)));
    const DataFormat srcA_format = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(operandB)));
    _llk_math_matmul_reuse_next_tile_<math_fidelity>(srcA_format, srcB_format, clear_src, block_done);
}

/**
 * @brief Initializes the row broadcast into DEST that runs beside the matmul of @ref llk_math_matmul_reuse_init.
 *
 * The broadcast copies the first row of a tile of a third buffer down every row of DEST tiles
 * (@ref llk_math_matmul_reuse_bcast_row), with the ALU formats of the matmul: the three operands must unpack to one
 * register format.
 *
 * @param operandA: Logical dataflow buffer identifier for input 0 (-> SrcB)
 * @param operandB: Logical dataflow buffer identifier for input 1 (-> SrcA)
 * @param operand: Logical dataflow buffer identifier of the rows (tiles, -> SrcB)
 * @note Call it once, with @ref llk_math_matmul_reuse_init in either order. 32x32 tiles only.
 */
inline void llk_math_matmul_reuse_bcast_row_init(
    const std::uint32_t operandA, const std::uint32_t operandB, const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    LLK_ASSERT(
        get_operand_dst_format(operand_id) == get_operand_dst_format(get_operand_id(operandA)) &&
            get_operand_dst_format(operand_id) == get_operand_dst_format(get_operand_id(operandB)),
        "llk_math_matmul_reuse_bcast_row_init: the rows must unpack to the register format of both matmul inputs");
    LLK_ASSERT(
        get_operand_tensor_shape(operand_id) == ckernel::DEFAULT_TENSOR_SHAPE,
        "llk_math_matmul_reuse_bcast_row_init: supports only 32x32 tiles");
    _llk_math_matmul_reuse_bcast_row_init_<DST_ACCUM_MODE>();
}

/**
 * @brief Initializes the row broadcast as the overload that names the operands does, without its checks of them: for a
 * kernel whose rows lie in a region of L1 that no dataflow buffer describes.
 *
 * @note Call it once, with @ref llk_math_matmul_reuse_init in either order. Always inlined: a call compiles to exactly
 *       the code of the LLK call it makes.
 */
TT_ALWAYS_INLINE void llk_math_matmul_reuse_bcast_row_init() {
    _llk_math_matmul_reuse_bcast_row_init_<DST_ACCUM_MODE>();
}

/**
 * @brief Copies the first row of the tile in SrcB down every row of num_tiles DEST tiles, dst_step apart from
 * dst_index on, then releases SrcB (and, with a 32-bit DEST, the zeroed SrcA).
 *
 * @param dst_index: Index of the first tile in the destination register
 * @param dst_step: Distance between consecutive tiles in the destination register
 * @param num_tiles: Number of DEST tiles the row is copied into, at least 1
 * @note Call @ref llk_math_matmul_reuse_init and @ref llk_math_matmul_reuse_bcast_row_init first. The products of
 *       @ref llk_math_matmul_reuse_tile follow with no init.
 */
inline void llk_math_matmul_reuse_bcast_row(
    const std::uint32_t dst_index, const std::uint32_t dst_step, const std::uint32_t num_tiles) {
    LLK_ASSERT(
        (num_tiles >= 1 &&
         dst_index + (num_tiles - 1) * dst_step < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_matmul_reuse_bcast_row: the tiles exceed dest capacity");
    _llk_math_matmul_reuse_bcast_row_<DST_ACCUM_MODE>(dst_index, dst_step, num_tiles);
}

/**
 * @brief Programs the row broadcast into a block's DEST tiles (@ref llk_math_matmul_reuse_bcast_rows_tile) beside the
 * matmul: the copies of each of the two rows that SrcB holds.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @note Call it once, after @ref llk_math_matmul_reuse_init. It takes the replay slots of
 *       @ref llk_math_matmul_reuse_bcast_row_init: call it instead of that one, or after it. On the unpack thread,
 *       @ref llk_unpack_matmul_tilize_in0_load_bcast_rows loads the rows.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_bcast_rows_init() {
    _llk_math_matmul_reuse_bcast_rows_init_<EN_32BIT_DEST>();
}

/**
 * @brief Programs the row broadcast into a block's DEST tiles as the overload without operands does, for rows that lie
 * in a dataflow buffer: with LLK asserts on, checks the buffer as @ref llk_math_matmul_reuse_bcast_row_init does.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @param operandA: Logical dataflow buffer identifier for input 0 (-> SrcB)
 * @param operandB: Logical dataflow buffer identifier for input 1 (-> SrcA)
 * @param operand: Logical dataflow buffer identifier of the rows (tiles, -> SrcB)
 * @note Call it once, after @ref llk_math_matmul_reuse_init. 32x32 tiles only. On the unpack thread,
 *       @ref llk_unpack_matmul_tilize_in0_bcast_row_init gives the buffer its buffer descriptor.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_bcast_rows_init(
    const std::uint32_t operandA, const std::uint32_t operandB, const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    LLK_ASSERT(
        get_operand_dst_format(operand_id) == get_operand_dst_format(get_operand_id(operandA)) &&
            get_operand_dst_format(operand_id) == get_operand_dst_format(get_operand_id(operandB)),
        "llk_math_matmul_reuse_bcast_rows_init: the rows must unpack to the register format of both matmul inputs");
    LLK_ASSERT(
        get_operand_tensor_shape(operand_id) == ckernel::DEFAULT_TENSOR_SHAPE,
        "llk_math_matmul_reuse_bcast_rows_init: supports only 32x32 tiles");
    _llk_math_matmul_reuse_bcast_rows_init_<EN_32BIT_DEST>();
}

/**
 * @brief Starts the row broadcast into a block at the first tiles of the DEST section: waits for the rows in SrcB and
 * points the Dest counter at the section's first tile.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @note Call @ref llk_math_matmul_reuse_bcast_rows_init first; then @ref llk_math_matmul_reuse_bcast_rows_tile once
 *       for each tile of the block, in the tiles' order, and @ref llk_math_matmul_reuse_bcast_rows_done.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_bcast_rows_start() {
    _llk_math_matmul_reuse_bcast_rows_start_<EN_32BIT_DEST>();
}

/**
 * @brief Copies row ROW of the rows in SrcB down every row of the DEST tile the Dest counter stands at, and moves the
 * counter on to the next tile.
 *
 * @tparam ROW: The row of SrcB's two top faces to copy, values = 0 - 1
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @note Between @ref llk_math_matmul_reuse_bcast_rows_start and @ref llk_math_matmul_reuse_bcast_rows_done, or
 *       @ref llk_math_matmul_reuse_bcast_rows_wait and @ref llk_math_matmul_reuse_bcast_rows_done_at.
 */
template <std::uint32_t ROW, bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_bcast_rows_tile() {
    _llk_math_matmul_reuse_bcast_rows_tile_<EN_32BIT_DEST, ROW>();
}

/**
 * @brief Starts the row broadcast into a block where @ref llk_math_matmul_reuse_block_at pointed the Dest counter:
 * waits for the rows in SrcB, as @ref llk_math_matmul_reuse_bcast_rows_start does, and leaves the counter where it
 * stands.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @note Call @ref llk_math_matmul_reuse_bcast_rows_init first; then @ref llk_math_matmul_reuse_bcast_rows_tile once
 *       for each tile of the block, in the tiles' order, and @ref llk_math_matmul_reuse_bcast_rows_done_at.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_bcast_rows_wait() {
    _llk_math_matmul_reuse_bcast_rows_wait_<EN_32BIT_DEST>();
}

/**
 * @brief Ends the row broadcast that @ref llk_math_matmul_reuse_bcast_rows_start opened: releases SrcB and takes the
 * Dest counter back to the DEST section's first tile, where the block's products start.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @note Products of @ref llk_math_matmul_reuse_next_tile can follow without another call.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_bcast_rows_done() {
    _llk_math_matmul_reuse_bcast_rows_done_<EN_32BIT_DEST>();
}

/**
 * @brief Ends the row broadcast that @ref llk_math_matmul_reuse_bcast_rows_wait opened: releases SrcB and takes the
 * Dest counter back to the block's first tile at Dest row dest_row.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode. A 16-bit DEST
 *         only: the function is a template so that it is checked where it is called.
 * @param dest_row: Dest row of the block's first tile, as passed to @ref llk_math_matmul_reuse_block_at
 * @note Products of @ref llk_math_matmul_reuse_next_tile can follow without another call.
 */
template <bool EN_32BIT_DEST = DST_ACCUM_MODE>
TT_ALWAYS_INLINE void llk_math_matmul_reuse_bcast_rows_done_at(const std::uint32_t dest_row) {
    LLK_ASSERT(
        llk_math_matmul_reuse_api_detail::is_dest_tile_row(dest_row),
        "llk_math_matmul_reuse_bcast_rows_done_at: dest_row is not the first row of a dest tile");
    _llk_math_matmul_reuse_bcast_rows_done_at_<EN_32BIT_DEST>(dest_row);
}
