// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// FPU (GMPOOL) variant of the block-max-of-eight pooling in
// sfpu/experimental/ckernel_sfpu_block_max8.h, with the same contract except
// that a block whose maximum is -0.0 or a denormal returns +0.0 (GMPOOL
// flushes exponent-zero inputs).
//
// Output row p, lane 4u + b holds block b of logical row 4p + u. For each p:
//   1. MOVD2B copies the face rows of logical rows 4p..4p+3 into SrcB rows
//      16..31, each face row twice: lanes 4u+0/1 get the left face row
//      (blocks 0, 1), lanes 4u+2/3 the right face row (blocks 2, 3).
//   2. TRNSPSRCB makes SrcB row 16 + c hold column c of every copy, so rows
//      16..23 hold the first block of each copy and rows 24..31 the second.
//   3. Two GMPOOLs reduce those eight rows: the even-block row is correct in
//      lanes b = 0, 2 and the odd-block row in lanes b = 1, 3.
// Finally MOVD2B/MOVB2D gather the 16 pooled rows into DST rows 0..15 and four
// SFPU instructions copy the odd lanes of rows 8..15 over rows 0..7.
//
// The out-of-place variant skips the lane reordering: it pools each face as is
// and writes the maxima into the next DST tile, so the source tile is kept.
//
// Wormhole differences from the Blackhole file: AddrMod is 2 bits, so the
// zero-advance ADDR_MOD_7 is reached as ADDR_MOD_3 with the addr mod base set;
// the unpacker cannot clear SrcB to 1.0, so the SFPU writes 1.0 into DST and a
// MOVD2B copies it into SrcB row 0 (GMPOOL's scaler); and each pool waits for
// the previous GMPOOL before its MOVB2A, as the ISA requires.

#pragma once

#include <cstdint>
#include <utility>

#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpi.h"
#include "sfpu/experimental/ckernel_sfpu_block_max8.h"

namespace ckernel
{

namespace block_max8_gmpool
{

// WH AddrMod is 2 bits: with the addr mod base set, ADDR_MOD_3 selects ADDR_MOD_7 (zero advance, hw_configure).
constexpr std::uint32_t ADDR_MOD = ADDR_MOD_3;
// Scores per block: each GMPOOL reduces this many transposed SrcB rows.
constexpr std::uint32_t BLOCK_WIDTH = 8;
// Output rows per tile. The odd-block maxima are gathered ODD_ROWS rows below the even-block maxima.
constexpr std::uint32_t OUTPUT_ROWS = 8;
constexpr std::uint32_t ODD_ROWS    = OUTPUT_ROWS;
// First SrcA row of the negative-infinity padding (rows 8..15) that the unpacker clears.
constexpr std::uint32_t SRCA_NEG_INF_ROW = 8;
// SrcB row GMPOOL reads its scaler from (SrcB counter at zero), and BF16 1.0 for it.
constexpr std::uint32_t SRCB_SCALER_ROW = 0;
constexpr std::uint32_t BF16_ONE        = 0x3F80;

/**
 * @brief Write 1.0 into DST rows ROW..ROW + 3 (all 16 columns) with the SFPU.
 *
 * @tparam ROW: First DST row, a multiple of four. The caller must own these rows and not need their contents.
 */
template <std::uint32_t ROW>
inline void store_scaler_rows()
{
    static_assert((ROW & 3) == 0, "a BF16 SFPSTORE covers an aligned group of four rows");
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, BF16_ONE);
    TTI_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD, ROW);     // Even columns.
    TTI_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD, ROW + 2); // Odd columns.
}

/**
 * @brief Copy DST row ROW, which holds 1.0 from @ref store_scaler_rows, into SrcB row 0.
 *
 * @note The SFPU stores must have finished, and SrcB must belong to the FPU: @ref start_moves waits for SrcB, and for
 *       the stores only when they come before it.
 */
template <std::uint32_t ROW>
inline void load_scaler()
{
    TTI_MOVD2B(p_mov::DEST_NORM, SRCB_SCALER_ROW, ADDR_MOD, p_movd2b::MOV_1_ROW, ROW);
}

/**
 * @brief Fill SrcB rows 16 + 4u .. 16 + 4u + 3 with the face rows of logical row 4p + u.
 *
 * Blocks 0/1 live in the left face row and 2/3 in the right face row, so each
 * face row is copied twice. After TRNSPSRCB, lane 4u + b of SrcB row 16 + c is
 * column c of that copy: lanes are already in output block order.
 *
 * @tparam P: Output row, 0 through 7.
 * @tparam U: Logical row within the group of four that output row P covers, 0 through 3.
 */
template <std::uint32_t P, std::uint32_t U>
inline void load_logical_row()
{
    constexpr std::uint32_t left = sfpu::block_max8::face_row_address(P) + U;
    constexpr std::uint32_t srcb = p_movd2b::SRC_ROW16_OFFSET + 4 * U;
    TTI_MOVD2B(p_mov::DEST_NORM, srcb + 0, ADDR_MOD, p_movd2b::MOV_1_ROW, left);
    TTI_MOVD2B(p_mov::DEST_NORM, srcb + 1, ADDR_MOD, p_movd2b::MOV_1_ROW, left);
    TTI_MOVD2B(p_mov::DEST_NORM, srcb + 2, ADDR_MOD, p_movd2b::MOV_1_ROW, left + FACE_R_DIM);
    TTI_MOVD2B(p_mov::DEST_NORM, srcb + 3, ADDR_MOD, p_movd2b::MOV_1_ROW, left + FACE_R_DIM);
}

/**
 * @brief Pool face columns [8 * HALF, 8 * HALF + 8) of the transposed rows into one DST row.
 *
 * SrcA rows 8..15 hold negative infinity from the unpacker clear, so the 16-row
 * GMPOOL is a max of eight. GMPOOL also maxes with its DST row, so that row is
 * first seeded with negative infinity from SrcA row 8. ZEROACC is avoided, as
 * in the Blackhole file, where its one-row mode clears from the target's 4-row
 * group to the end of its 8-row block (measured), which would also clear input
 * rows that later output rows still read. On Wormhole it clears one row, but it
 * can land after a following SFPSTORE (ISA ZEROACC.md). GMPOOL zeroes the three
 * rows below its target. In the in-place path, load_logical_row already read
 * those rows. In the out-of-place path, they are scratch rows of tile
 * dst_index + 1.
 *
 * @tparam HALF: 0 pools SrcB rows 16..23, 1 pools rows 24..31. Each SrcB lane holds two blocks: one face-row
 *         copy in the in-place path, one face row in the out-of-place path. HALF selects the first or second block.
 * @tparam DST_ROW: DST row that receives the maxima.
 */
template <std::uint32_t HALF, std::uint32_t DST_ROW>
inline void pool_half()
{
    constexpr std::uint32_t srcb = p_movb2a::SRCB_ROW16_OFFSET + BLOCK_WIDTH * HALF;
    TTI_MOVA2D(p_mov::DEST_NORM, SRCA_NEG_INF_ROW, ADDR_MOD, p_mova2d::MOV_1_ROW, DST_ROW);
    // MOVB2A must not start exactly three cycles after a GMPOOL starts (ISA MOVB2A).
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH);
    TTI_MOVB2A(p_movb2a::SRCA_ZERO_OFFSET + 0, ADDR_MOD, p_movb2a::MOV_4_ROWS, srcb + 0);
    TTI_MOVB2A(p_movb2a::SRCA_ZERO_OFFSET + 4, ADDR_MOD, p_movb2a::MOV_4_ROWS, srcb + 4);
    TTI_GATESRCRST(1 /*reset_srcb_gate_control*/, 1 /*reset_srca_gate_control*/);
    TTI_GMPOOL(p_setrwc::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD, p_gpool::INDEX_DIS, DST_ROW);
}

/**
 * @brief Pool face G of the tile at the DST base into rows 16G (first block of each face row) and 16G + 4 (second) of the next tile.
 *
 * MOVD2B copies the face rows unchanged, so after TRNSPSRCB lane i of SrcB row
 * 16 + c is column c of face row i, and lane i of each pooled row is a block of face row i.
 *
 * @tparam G: Face, 0 through 3.
 */
template <std::uint32_t G>
inline void pool_face_out_of_place()
{
    // Rows per MOV_4_ROWS move, and the row gap between the first-block and second-block maxima of a face.
    constexpr std::uint32_t ROW_STRIDE = 4;
    constexpr std::uint32_t face       = G * FACE_R_DIM;
    constexpr std::uint32_t out        = TILE_NUM_FACES * FACE_R_DIM + face; // Same face of the next BF16 DST tile.
    TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 0 * ROW_STRIDE, ADDR_MOD, p_movd2b::MOV_4_ROWS, face + 0 * ROW_STRIDE);
    TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 1 * ROW_STRIDE, ADDR_MOD, p_movd2b::MOV_4_ROWS, face + 1 * ROW_STRIDE);
    TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 2 * ROW_STRIDE, ADDR_MOD, p_movd2b::MOV_4_ROWS, face + 2 * ROW_STRIDE);
    TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 3 * ROW_STRIDE, ADDR_MOD, p_movd2b::MOV_4_ROWS, face + 3 * ROW_STRIDE);
    TTI_GATESRCRST(1 /*reset_srcb_gate_control*/, 1 /*reset_srca_gate_control*/);
    TTI_TRNSPSRCB;
    TTI_GATESRCRST(1 /*reset_srcb_gate_control*/, 1 /*reset_srca_gate_control*/);
    pool_half<0 /*HALF*/, out>();
    pool_half<1 /*HALF*/, out + ROW_STRIDE>();
}

/**
 * @brief Copy the four logical rows of output row P into SrcB rows 16..31, each face row twice.
 *
 * @tparam P: Output row, 0 through 7.
 */
template <std::uint32_t P>
inline void load_output_row()
{
    load_logical_row<P, 0 /*U*/>();
    load_logical_row<P, 1 /*U*/>();
    load_logical_row<P, 2 /*U*/>();
    load_logical_row<P, 3 /*U*/>();
}

/**
 * @brief Transpose the rows that @ref load_output_row loaded and pool them: even-block maxima for output row P at its
 *        left-face DST row, odd-block maxima 16 rows below.
 *
 * @tparam P: Output row, 0 through 7.
 */
template <std::uint32_t P>
inline void pool_loaded_row()
{
    constexpr std::uint32_t left = sfpu::block_max8::face_row_address(P);
    TTI_GATESRCRST(1 /*reset_srcb_gate_control*/, 1 /*reset_srca_gate_control*/);
    TTI_TRNSPSRCB;
    TTI_GATESRCRST(1 /*reset_srcb_gate_control*/, 1 /*reset_srca_gate_control*/);
    pool_half<0 /*HALF*/, left>();
    pool_half<1 /*HALF*/, left + FACE_R_DIM>();
}

// Expand over output rows at compile time so every DST row address is an instruction immediate.
template <std::uint32_t... P>
inline void pool_rows(std::integer_sequence<std::uint32_t, P...>)
{
    ((load_output_row<P>(), pool_loaded_row<P>()), ...);
}

template <std::uint32_t... P>
inline void gather_all(std::integer_sequence<std::uint32_t, P...>)
{
    (TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + P, ADDR_MOD, p_movd2b::MOV_1_ROW, sfpu::block_max8::face_row_address(P)), ...);
    (TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + ODD_ROWS + P, ADDR_MOD, p_movd2b::MOV_1_ROW, sfpu::block_max8::face_row_address(P) + FACE_R_DIM),
     ...);
}

/**
 * @brief Prepare the FPU moves on the tile at the DST base and return the caller's Src zero flag for @ref finish_moves.
 */
inline std::uint32_t start_moves()
{
    LLK_ASSERT(
        math::src_zero_flag_srca_fmt == to_underlying(DataFormat::Float16_b) && math::src_zero_flag_srcb_fmt == to_underlying(DataFormat::Float16_b),
        "FPU block max8 requires Float16_b SrcA and SrcB");
    // MOVD2B does not wait for SrcB, and MOVB2A does not wait for SrcA. Drain math and the SFPU first so that a
    // pending SETRWC(CLR_AB) bank flip and earlier SFPU stores (the mask, or the out-of-place scaler) land before
    // the moves.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU | p_stall::MATH | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    // Keep exponent-zero BF16 bit patterns intact through the moves, as transpose_dest does. Save the
    // caller's flag first: a following matmul asserts the operand default, while a copy_init caller keeps it set.
    const std::uint32_t saved_zero_flag = math::src_zero_flag_hw;
    math::_configure_preserve_zero_flag_state_();
    return saved_zero_flag;
}

/**
 * @brief Release SrcA/SrcB and restore the Src zero flag that @ref start_moves returned.
 *
 * @param saved_zero_flag: Value of math::src_zero_flag_hw that @ref start_moves saved. 0xff means that
 *        the flag state is unknown, so it is invalidated instead of restored.
 */
inline void finish_moves(std::uint32_t saved_zero_flag)
{
    // SET_ABD also returns the DST row counter to zero.
    TTI_SETRWC(p_setrwc::CLR_AB, 0 /*rwc_cr*/, 0 /*rwc_d*/, 0 /*rwc_b*/, 0 /*rwc_a*/, p_setrwc::SET_ABD);
    // Restore the caller's flag so the next op needs no re-init. An unknown saved value stays unknown.
    if (saved_zero_flag == 0xff)
    {
        math::_invalidate_src_zero_flag_state_();
    }
    else
    {
        math::_configure_src_zero_flag_(saved_zero_flag != 0);
    }
}

/**
 * @brief Clear the addr mod base once the FPU and SFPU have drained, so the next op gets ADDR_MOD_0..3 back.
 */
inline void drain_and_clear_addr_mod_base()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH | p_stall::WAIT_SFPU);
    math::clear_addr_mod_base();
}

} // namespace block_max8_gmpool

/**
 * @brief Initialize SFPU state for masking and the final merge.
 *
 * @note Call after @ref _llk_math_hw_configure_ (compute_kernel_hw_startup), which leaves ADDR_MOD_7 at
 *       zero advance for the FPU moves, and before @ref _llk_math_block_max8_fpu_.
 */
inline void _llk_math_block_max8_fpu_init_()
{
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
}

/**
 * @brief Replace one BF16 DST tile with 128 block maxima in its first eight physical rows, using GMPOOL.
 *
 * Masking (partial tiles only) runs on the SFPU before pooling. The pooled rows
 * are gathered through SrcB, SrcA/SrcB are released, and a final SFPU pass takes
 * the odd lanes from the odd-block rows, since GMPOOL writes whole rows only.
 *
 * @param dst_index: Tile index in the acquired BF16 DST.
 * @param valid_scores: Length of the valid row-major prefix, from zero through 1024.
 * @note Call @ref _llk_math_block_max8_fpu_init_ first. The unpack thread must
 *       issue @ref _llk_unpack_block_max8_fpu_ for each call.
 * @note SrcA and SrcB must be configured as Float16_b. The moves and GMPOOL read
 *       them in their configured format, and Float16 gives wrong maxima.
 */
inline void _llk_math_block_max8_fpu_(std::uint32_t dst_index, std::uint32_t valid_scores)
{
    using namespace block_max8_gmpool;

    // Rows 0..3 once output row 0 has loaded them: row 0 is seeded and pooled into, 1..3 are zeroed by its GMPOOL.
    constexpr std::uint32_t SCALER_ROW = sfpu::block_max8::face_row_address(0);

    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    math::reset_counters(p_setrwc::SET_ABD_F);
    // The SFPI mask loads and stores with ADDR_MOD_3, which needs the base set like the moves.
    math::set_addr_mod_base();
    if (valid_scores < TILE_R_DIM * TILE_C_DIM)
    {
        TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
        sfpu::_calculate_block_max8_mask_(valid_scores);
    }
    const std::uint32_t saved_zero_flag = start_moves();

    // The scaler goes into rows that output row 0 has already read: the SFPU waits for those reads, the MOVD2B for the stores.
    load_output_row<0 /*P*/>();
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    store_scaler_rows<SCALER_ROW>();
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    load_scaler<SCALER_ROW>();
    pool_loaded_row<0 /*P*/>();
    pool_rows(std::integer_sequence<std::uint32_t, 1, 2, 3, 4, 5, 6, 7> {});

    gather_all(std::make_integer_sequence<std::uint32_t, OUTPUT_ROWS> {});
    TTI_GATESRCRST(1 /*reset_srcb_gate_control*/, 1 /*reset_srca_gate_control*/);
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 0, ADDR_MOD, p_movb2d::MOV_4_ROWS, 0 /*dst*/);
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 4, ADDR_MOD, p_movb2d::MOV_4_ROWS, 4 /*dst*/);
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 8, ADDR_MOD, p_movb2d::MOV_4_ROWS, 8 /*dst*/);
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 12, ADDR_MOD, p_movb2d::MOV_4_ROWS, 12 /*dst*/);
    finish_moves(saved_zero_flag);

    // Rows 0..7 hold even-block maxima in every lane; odd lanes (address + 2) come from rows 8..15.
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    TTI_SFPLOAD(p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD, ODD_ROWS + 2);
    TTI_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD, 0 + 2);
    TTI_SFPLOAD(p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD, ODD_ROWS + 4 + 2);
    TTI_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD, 4 + 2);
    drain_and_clear_addr_mod_base();
}

/**
 * @brief Pool all 1024 scores of one BF16 DST tile into the next DST tile with GMPOOL. The source tile does not change.
 *
 * Block h of physical face row i in face g (lanes 8h through 8h + 7) lands in
 * lane i of physical row 16g + 4h of tile dst_index + 1. A full-tile pack puts it
 * at offset 256g + 64h + i. All 16 lanes of those eight rows hold maxima, and
 * the other rows of tile dst_index + 1 are scratch. No scores are masked. A
 * block whose maximum is -0.0 or a denormal returns +0.0.
 *
 * @tparam Dst: DST sync mode, SyncHalf or SyncFull.
 * @param dst_index: Source tile index in the acquired BF16 DST. Tile dst_index + 1 must also be in it.
 * @note Needs no init beyond @ref _llk_math_hw_configure_, which leaves ADDR_MOD_7 at zero advance. The unpack
 *       thread must issue @ref _llk_unpack_block_max8_fpu_ for each call. SrcA and SrcB must be configured as Float16_b.
 */
template <DstSync Dst>
inline void _llk_math_block_max8_fpu_out_of_place_(std::uint32_t dst_index)
{
    using namespace block_max8_gmpool;

    // The output rows are immediates relative to tile dst_index, so an output past the acquired DST would overwrite DST
    // the math thread does not own.
    constexpr std::uint32_t DEST_SLOTS = get_dest_max_tiles<Dst, false /*ACCUM_MODE*/, DstTileShape::Tile32x32>();
    LLK_ASSERT((get_dest_max_tiles_rt<Dst, DstTileShape::Tile32x32>() == DEST_SLOTS), "FPU block max8 out of place requires BF16 DST accumulation");
    LLK_ASSERT(dst_index + 1 < DEST_SLOTS, "Output tile dst_index + 1 exceeds the acquired BF16 DST");

    // Scratch rows of the output tile for the scaler: row 64 is seeded and pooled into, 65..67 are zeroed later.
    constexpr std::uint32_t SCALER_ROW = TILE_NUM_FACES * FACE_R_DIM;

    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    math::reset_counters(p_setrwc::SET_ABD_F);
    math::set_addr_mod_base();
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    store_scaler_rows<SCALER_ROW>();
    const std::uint32_t saved_zero_flag = start_moves();
    load_scaler<SCALER_ROW>();
    pool_face_out_of_place<0 /*G*/>();
    pool_face_out_of_place<1 /*G*/>();
    pool_face_out_of_place<2 /*G*/>();
    pool_face_out_of_place<3 /*G*/>();
    finish_moves(saved_zero_flag);
    drain_and_clear_addr_mod_base();
}

} // namespace ckernel
