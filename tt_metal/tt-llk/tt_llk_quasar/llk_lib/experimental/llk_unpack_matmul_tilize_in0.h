// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "cunpack_common.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"
#include "llk_unpack_tilize.h"
#include "tensor_shape.h"

/*************************************************************************
 * LLK UNPACK MATMUL, INPUT 0 TILIZED FROM ROW-MAJOR L1
 *************************************************************************/

// A matmul whose input 0 is row-major in L1. UNP_B tilizes each input 0 tile straight into SrcB with UNPACR_TILIZE,
// so input 0 needs no tilize pass through DEST and the packer. UNP_A unpacks input 1 tiles into SrcA, as the tiled
// matmul does.
//
// Input 0 positions are L1 offsets from the start of its buffer descriptor, in rows one tile wide (32 datums), the unit
// of _llk_unpack_tilize_set_src_offset_. The row pitch is separate from the tile width, so a tile can start at any row
// of a source whose rows are wider than one tile, or that holds several tiles side by side.
//
// The operands are loaded one tile at a time, in any order the math consumes them: _llk_unpack_matmul_tilize_in0_load_in0_
// and _llk_unpack_matmul_tilize_in0_load_in1_. The math side is _llk_math_matmul_reuse_tile_, which releases one source
// register a product, so each operand is loaded only when it changes.
//
// UNP_B also loads the row of a row broadcast into Dest (_llk_unpack_matmul_tilize_in0_load_bcast_row_, with
// _llk_math_matmul_reuse_bcast_row_ on the math thread): the first row of a tile of a tiled buffer, e.g. a bias, between
// two blocks of products. Such a load names the buffer descriptor of its own buffer and leaves the configuration of
// the init as it is, so input 0's loads follow it with no init, once _llk_unpack_matmul_tilize_in0_bcast_row_done_ has
// cleared UNP_B's counters. With the tiled buffer on a descriptor other than input 0's, neither is programmed again
// between the blocks.
//
// For the products of a block (_llk_math_matmul_reuse_next_tile_): UNP_A hands a SrcA bank that the math thread
// released back to it with the tile it holds (_llk_unpack_matmul_tilize_in0_rewrite_in1_init_, _rewrite_in1_), and
// UNP_B loads the first rows of two tiles into SrcB for the row broadcast into a block's tiles
// (_llk_unpack_matmul_tilize_in0_load_bcast_rows_, and _load_packed_bcast_rows_ from a tile that holds such rows packed).

/**
 * @brief Configures UNP_B to tilize input 0 from row-major L1 into SrcB and UNP_A to unpack input 1 tiles into SrcA.
 *
 * Disables transpose on both unpackers, clears the row masking a strided reduce leaves on UNP_A, clears UNP_B's tile,
 * face and row counters and writes UNP_B's UNPACK_TILIZE strides. Formats come from the unpacker hardware configuration
 * and are not changed here.
 *
 * @param in0_shape: Input 0 tile shape. Only 32x32 tiles are supported.
 * @param in1_shape: Input 1 tile shape. Only 32x32 tiles are supported: each load unpacks one whole tile.
 * @param row_pitch_faces: L1 distance between consecutive rows of input 0, in face rows (16 datums), values = 1 - 65535.
 *        A row-major source n tiles wide has a pitch of n * in0_shape.num_faces_c_dim.
 * @note Program the buffer descriptors of both inputs before the first unpack.
 * @note On the math thread, pair with @ref _llk_math_matmul_reuse_init_.
 */
inline void _llk_unpack_matmul_tilize_in0_init_(
    const ckernel::TensorShape& in0_shape, const ckernel::TensorShape& in1_shape, const std::uint32_t row_pitch_faces)
{
    constexpr std::uint32_t row_pitch_faces_max = THCON_UNPACKER1_REG2_UNPACK_STRIDE_OFFSET_0_MASK >> THCON_UNPACKER1_REG2_UNPACK_STRIDE_OFFSET_0_SHAMT;
    LLK_ASSERT(in0_shape == ckernel::DEFAULT_TENSOR_SHAPE, "matmul input 0 tilize supports only 32x32 tiles");
    LLK_ASSERT(in1_shape == ckernel::DEFAULT_TENSOR_SHAPE, "matmul input 1 loads support only 32x32 tiles");
    LLK_ASSERT(row_pitch_faces >= 1 && row_pitch_faces <= row_pitch_faces_max, "row pitch exceeds the STRIDE_OFFSET_0 field");

    // The tiny tile strided reduce init leaves these set, clear them so the input 1 unpack writes every row.
    ckernel::cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
    ckernel::cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
    ckernel::cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    ckernel::cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);

    // UNP_B's tilize strides as whole words, which also clears UNPACKER1's STRIDE_NO_WRITE.
    ckernel::unpack::unpack_tilize_cfg_u unpk_cfg                               = {};
    unpk_cfg.f.src_z_stride                                                     = in0_shape.num_faces_c_dim; // unused: the loads keep the Z counter at zero
    unpk_cfg.f.dst_z_stride                                                     = 1;                         // a tile column in SrcB, in faces
    unpk_cfg.f.stride_val_source                                                = 0;                         // row k reads from start + k * STRIDE_OFFSET_0
    unpk_cfg.f.stride_offset_0                                                  = row_pitch_faces;
    ckernel::trisc::cfg[THCON_UNPACKER1_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = unpk_cfg.val[0];
    ckernel::trisc::cfg[THCON_UNPACKER1_REG2_UNPACK_STRIDE_OFFSET_0_ADDR32]     = unpk_cfg.val[2];
}

/**
 * @brief Tilizes the input 0 tile at in0_row into SrcB.
 *
 * Leaves UNP_B's counters cleared, so loads can follow each other in any order.
 *
 * @param tensor_shape: Input 0 tile shape.
 * @param in0_buf_desc_id: Buffer descriptor of input 0 (UNP_B), values = 0 - 16
 * @param in0_row: L1 offset of the tile, in rows one tile wide from the buffer descriptor's base.
 * @note Call @ref _llk_unpack_matmul_tilize_in0_init_ first. Each load sets SrcB's dvalid for one product of
 *       @ref _llk_math_matmul_reuse_tile_.
 */
inline void _llk_unpack_matmul_tilize_in0_load_in0_(const ckernel::TensorShape& tensor_shape, const std::uint32_t in0_buf_desc_id, const std::uint32_t in0_row)
{
    _llk_unpack_tilize_set_src_offset_<ckernel::p_unpacr::UNP_B>(tensor_shape, in0_row);
    // A product that reads this tile takes no wait on SrcB's valid bit: see llk_math_matmul_reuse.h.
    TT_UNPACR_TILIZE(
        0 /*Reserved*/, 1 /*Cntr_Reset_mask*/, 0 /*Dst_Z_Cntr_inc*/, 0 /*Src_Z_Cntr_inc*/, ckernel::p_unpacr::UNP_B, in0_buf_desc_id, 1 /*SetDatValid*/);
}

/**
 * @brief Unpacks input 1 tile in1_tile into SrcA.
 *
 * @param in1_buf_desc_id: Buffer descriptor of input 1 (UNP_A), values = 0 - 16
 * @param in1_tile: Index of the tile from the buffer descriptor's base.
 * @note Call @ref _llk_unpack_matmul_tilize_in0_init_ first. Each load sets SrcA's dvalid for one product of
 *       @ref _llk_math_matmul_reuse_tile_.
 */
inline void _llk_unpack_matmul_tilize_in0_load_in1_(const std::uint32_t in1_buf_desc_id, const std::uint32_t in1_tile)
{
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_A, 0 /*Value*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_A, in1_tile);
    TT_UNPACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, in1_buf_desc_id, 1 /*SetDatValid*/);
}

/**
 * @brief Clears UNP_A's tile, face and row counters for the hand-backs of
 * @ref _llk_unpack_matmul_tilize_in0_rewrite_in1_, which name a row of a tile by the instruction's own indices.
 *
 * @note Call it before the first such hand-back; the loads of @ref _llk_unpack_matmul_tilize_in0_load_in1_ leave the
 *       face and row counters as they are, and the destination tile counter clear.
 */
inline void _llk_unpack_matmul_tilize_in0_rewrite_in1_init_()
{
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_A, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_A, 0 /*Value*/);
}

/**
 * @brief Hands the SrcA bank that the math thread released last back to it, with the input 1 tile the bank holds, by
 * unpacking the first row of that tile's first face into it again.
 *
 * SrcA has two banks, and the hand-back relies on a released bank keeping its tile until an unpack or a clear writes
 * it. Two input 1 tiles that the products take in turn, e.g. the two weight tiles of one K step, are therefore
 * unpacked once each: a product that releases SrcA moves the math thread to the other bank, and this hand-back makes
 * the released one valid again for the product after. The row is written over itself and its unpack sets SrcA's
 * dvalid. The unpacker takes the hand-back as it takes a load, so it queues with the loads around it and reaches the
 * bank as they do.
 *
 * @param in1_buf_desc_id: Buffer descriptor of input 1 (UNP_A), values = 0 - 16
 * @param in1_tile: Index from the buffer descriptor's base of the tile the released bank holds.
 * @note Call @ref _llk_unpack_matmul_tilize_in0_rewrite_in1_init_ first: the hand-back sets UNP_A's source tile
 *       counter alone and takes the others clear. One hand-back for every release whose tile is taken again, in the
 *       order of the releases, and the next tiles' loads behind the last: the unpacker's bank and the math thread's
 *       then stay in step. The tile in L1 must be the one that was unpacked into the bank; SrcA's format stays as it
 *       is.
 * @note On the math side, pair with @ref _llk_math_matmul_reuse_next_tile_ or @ref _llk_math_matmul_reuse_tile_.
 */
inline void _llk_unpack_matmul_tilize_in0_rewrite_in1_(const std::uint32_t in1_buf_desc_id, const std::uint32_t in1_tile)
{
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_A, in1_tile);
    TT_UNPACR0_ROW(
        0 /*Dst_Row_Idx*/,
        0 /*Src_Row_Idx*/,
        0 /*Dst_Face_Idx*/,
        0 /*Src_Face_Idx*/,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        in1_buf_desc_id,
        1 /*SetDatValid*/);
}

/**
 * @brief Loads the first row of a tile of a tiled buffer into SrcB, for the row broadcast into Dest of
 * @ref _llk_math_matmul_reuse_bcast_row_.
 *
 * Unpacks the tile's two top faces, whose first rows are the tile's first row, into SrcB's faces 0 and 1 and sets
 * SrcB's dvalid once: one load serves every Dest tile the math copies the row into. With a 32-bit Dest the math adds
 * the row onto SrcA, so SrcA is zeroed and its dvalid set first.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode
 * @param buf_desc_id: Buffer descriptor of the tiled buffer (UNP_B), values = 0 - 16
 * @param l1_tile_idx: Index of the tile from the buffer descriptor's base.
 * @note Call @ref _llk_unpack_matmul_tilize_in0_init_ first. 32x32 tiles only, in the register format of input 0.
 * @note Both source registers must be free: issue it where the last product released both. Before the next input 0
 *       load, call @ref _llk_unpack_matmul_tilize_in0_bcast_row_done_. Input 0's loads name input 0's own buffer
 *       descriptor: keep the tiled buffer on another one, or program input 0's again.
 */
template <bool EN_32BIT_DEST>
inline void _llk_unpack_matmul_tilize_in0_load_bcast_row_(const std::uint32_t buf_desc_id, const std::uint32_t l1_tile_idx)
{
    if constexpr (EN_32BIT_DEST)
    {
        // ELWADD takes both source registers: SrcA zeroed, with its dvalid (nop_insn_for_unused_unpacker_engine).
        TTI_UNPACR_NOP(
            ckernel::p_unpacr::UNP_A,
            1 /*Set_Dvalid*/,
            0 /*Stall_Cntrl*/,
            0 /*Bank_Clr_Ctrl*/,
            ckernel::p_unpacr::UNP_CLRSRC_ZERO,
            ckernel::p_unpacr::UNP_CLRSRC);
    }
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, l1_tile_idx);
    TT_UNPACR1_FACE(0 /*Dst_Face_Idx*/, 0 /*Src_Face_Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
    TT_UNPACR1_FACE(1 /*Dst_Face_Idx*/, 1 /*Src_Face_Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
}

/**
 * @brief Loads the first rows of two tiles of a tiled buffer into SrcB, one under the other, for the row broadcasts
 * into Dest of @ref _llk_math_matmul_reuse_bcast_rows_tile_.
 *
 * Unpacks the first row of each tile's two top faces, which is the tile's first row, into rows 0 (tile l1_tile_idx_0)
 * and 1 (tile l1_tile_idx_1) of SrcB's faces 0 and 1, and sets SrcB's dvalid once: one load serves every Dest tile the
 * math copies either row into.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode
 * @param buf_desc_id: Buffer descriptor of the tiled buffer (UNP_B), values = 0 - 16
 * @param l1_tile_idx_0: Index from the buffer descriptor's base of the tile whose first row goes to SrcB row 0.
 * @param l1_tile_idx_1: The same for SrcB row 1.
 * @note Call @ref _llk_unpack_matmul_tilize_in0_init_ first. 32x32 tiles only, in the register format of input 0, and
 *       a 16-bit Dest (the math copies with MOVB2D). Before the next input 0 load, call
 *       @ref _llk_unpack_matmul_tilize_in0_bcast_row_done_. Input 0's loads name input 0's own buffer descriptor: keep
 *       the tiled buffer on another one, or program input 0's again.
 */
template <bool EN_32BIT_DEST>
inline void _llk_unpack_matmul_tilize_in0_load_bcast_rows_(
    const std::uint32_t buf_desc_id, const std::uint32_t l1_tile_idx_0, const std::uint32_t l1_tile_idx_1)
{
    static_assert(!EN_32BIT_DEST, "the row broadcast into a block's tiles copies with MOVB2D: a 16-bit Dest");
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, l1_tile_idx_0);
    TT_UNPACR1_ROW(
        0 /*Dst_Row_Idx*/,
        0 /*Src_Row_Idx*/,
        0 /*Dst_Face_Idx*/,
        0 /*Src_Face_Idx*/,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        buf_desc_id,
        0 /*SetDatValid*/);
    TT_UNPACR1_ROW(
        0 /*Dst_Row_Idx*/,
        0 /*Src_Row_Idx*/,
        1 /*Dst_Face_Idx*/,
        1 /*Src_Face_Idx*/,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        buf_desc_id,
        0 /*SetDatValid*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, l1_tile_idx_1);
    TT_UNPACR1_ROW(
        1 /*Dst_Row_Idx*/,
        0 /*Src_Row_Idx*/,
        0 /*Dst_Face_Idx*/,
        0 /*Src_Face_Idx*/,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        buf_desc_id,
        0 /*SetDatValid*/);
    TT_UNPACR1_ROW(
        1 /*Dst_Row_Idx*/,
        0 /*Src_Row_Idx*/,
        1 /*Dst_Face_Idx*/,
        1 /*Src_Face_Idx*/,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        buf_desc_id,
        1 /*SetDatValid*/);
}

/**
 * @brief Loads the first rows of two tiles into SrcB, one under the other, as
 * @ref _llk_unpack_matmul_tilize_in0_load_bcast_rows_ does, from ONE tile of a tiled buffer that holds such rows
 * packed: a tile's first row as two rows of a face, the 16 values of its top-left face and then those of its
 * top-right face.
 *
 * Unpacks rows src_row_idx_0 and src_row_idx_0 + 1 of face src_face_idx of tile l1_tile_idx into row 0 of SrcB's faces
 * 0 and 1, rows src_row_idx_1 and src_row_idx_1 + 1 into row 1 of them, and sets SrcB's dvalid once.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode
 * @param buf_desc_id: Buffer descriptor of the tiled buffer (UNP_B), values = 0 - 16
 * @param l1_tile_idx: Index from the buffer descriptor's base of the tile that holds the packed rows.
 * @param src_face_idx: The face of that tile that holds them, values = 0 - 3
 * @param src_row_idx_0: The face's row with the first half of the row for SrcB row 0, values = 0 - 14
 * @param src_row_idx_1: The same for SrcB row 1.
 * @note Call @ref _llk_unpack_matmul_tilize_in0_init_ first. 32x32 tiles only, in the register format of input 0, and
 *       a 16-bit Dest (the math copies with MOVB2D). Before the next input 0 load, call
 *       @ref _llk_unpack_matmul_tilize_in0_bcast_row_done_. Input 0's loads name input 0's own buffer descriptor: keep
 *       the tiled buffer on another one, or program input 0's again.
 */
template <bool EN_32BIT_DEST>
inline void _llk_unpack_matmul_tilize_in0_load_packed_bcast_rows_(
    const std::uint32_t buf_desc_id,
    const std::uint32_t l1_tile_idx,
    const std::uint32_t src_face_idx,
    const std::uint32_t src_row_idx_0,
    const std::uint32_t src_row_idx_1)
{
    static_assert(!EN_32BIT_DEST, "the row broadcast into a block's tiles copies with MOVB2D: a 16-bit Dest");
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, l1_tile_idx);
    TT_UNPACR1_ROW(
        0 /*Dst_Row_Idx*/,
        src_row_idx_0,
        0 /*Dst_Face_Idx*/,
        src_face_idx,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        buf_desc_id,
        0 /*SetDatValid*/);
    TT_UNPACR1_ROW(
        0 /*Dst_Row_Idx*/,
        src_row_idx_0 + 1,
        1 /*Dst_Face_Idx*/,
        src_face_idx,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        buf_desc_id,
        0 /*SetDatValid*/);
    TT_UNPACR1_ROW(
        1 /*Dst_Row_Idx*/,
        src_row_idx_1,
        0 /*Dst_Face_Idx*/,
        src_face_idx,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        buf_desc_id,
        0 /*SetDatValid*/);
    TT_UNPACR1_ROW(
        1 /*Dst_Row_Idx*/,
        src_row_idx_1 + 1,
        1 /*Dst_Face_Idx*/,
        src_face_idx,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        buf_desc_id,
        1 /*SetDatValid*/);
}

/**
 * @brief Clears UNP_B's tile, face and row counters after the loads of @ref _llk_unpack_matmul_tilize_in0_load_bcast_row_,
 * as @ref _llk_unpack_matmul_tilize_in0_init_ leaves them for the loads of input 0.
 */
inline void _llk_unpack_matmul_tilize_in0_bcast_row_done_()
{
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);
}
