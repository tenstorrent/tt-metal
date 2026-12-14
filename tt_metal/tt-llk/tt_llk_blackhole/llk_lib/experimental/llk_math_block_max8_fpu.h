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

#pragma once

#include <cstdint>
#include <utility>

#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_reduce.h"
#include "sfpi.h"
#include "sfpu/experimental/ckernel_sfpu_block_max8.h"

namespace ckernel
{

namespace block_max8_gmpool
{

// All-zero address modifier for the FPU instructions below: ADDR_MOD_7 at its zero-advance invariant (hw_configure).
constexpr hal::AddressModifier ADDR_MOD = hal::AddressModifier::AddrMod7;
// Scores per block: each GMPOOL reduces this many transposed SrcB rows.
constexpr std::uint32_t BLOCK_WIDTH = 8;
// Output rows per tile. The odd-block maxima are gathered ODD_ROWS rows below the even-block maxima.
constexpr std::uint32_t OUTPUT_ROWS = 8;
constexpr std::uint32_t ODD_ROWS    = OUTPUT_ROWS;
// First SrcA row of the negative-infinity padding (rows 8..15) that the unpacker clears.
constexpr std::uint32_t SRCA_NEG_INF_ROW = 8;

namespace move = hal::move;

// One Dest row into one SrcB row.
template <std::uint32_t SrcBRow, std::uint32_t DestRow>
inline constexpr move::Transfer<move::Dst, move::SrcB> dest_row_to_srcb {
    .from_row = DestRow, .to_row = SrcBRow, .number_of_rows = move::rows::One, .address_modifier = ADDR_MOD};

// The gathered maxima, SrcB face 1, back into Dest rows 0..15.
inline constexpr move::Span<move::SrcB, move::Dst> gathered_maxima_to_dest {
    .from_row = move::face(1).row(0), .to_row = 0, .rows = move::rows::Face, .address_modifier = ADDR_MOD};

template <typename = void>
inline __attribute__((always_inline)) void gate_src_reset()
{
    (hal::tensix_registers::SrcA | hal::tensix_registers::SrcB).reset_gate_control();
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
    constexpr std::uint32_t srcb = move::face(1).row(4 * U);
    // Each face row into two consecutive SrcB rows: the left face row, then the right one.
    constexpr hal_lib::Strided<move::Dst, move::SrcB> left_row_twice {.first = dest_row_to_srcb<srcb + 0, left>, .count = 2, .from_stride = 0, .to_stride = 1};
    constexpr hal_lib::Strided<move::Dst, move::SrcB> right_row_twice {
        .first = dest_row_to_srcb<srcb + 2, left + FACE_R_DIM>, .count = 2, .from_stride = 0, .to_stride = 1};
    hal_lib::move<left_row_twice>();
    hal_lib::move<right_row_twice>();
}

/**
 * @brief Pool face columns [8 * HALF, 8 * HALF + 8) of the transposed rows into one DST row.
 *
 * SrcA rows 8..15 hold negative infinity from the unpacker clear, so the 16-row
 * GMPOOL is a max of eight. GMPOOL also maxes with its DST row, so that row is
 * first seeded with negative infinity from SrcA row 8. ZEROACC is avoided: on
 * Blackhole its one-row mode clears from the target's 4-row group to the end
 * of its 8-row block (measured), which would also clear input rows that later
 * output rows still read. GMPOOL zeroes the three rows below its target. In
 * the in-place path, load_logical_row already read those rows. In the
 * out-of-place path, they are scratch rows of tile dst_index + 1.
 *
 * @tparam HALF: 0 pools SrcB rows 16..23, 1 pools rows 24..31. Each SrcB lane holds two blocks: one face-row
 *         copy in the in-place path, one face row in the out-of-place path. HALF selects the first or second block.
 * @tparam DST_ROW: DST row that receives the maxima.
 */
template <std::uint32_t HALF, std::uint32_t DST_ROW>
inline void pool_half()
{
    // The odd address modifier makes this one-row MOVA2D move the aligned four-row group on Blackhole
    // (UnsupportedFunctionality): DST_ROW is four-aligned and SrcA rows 8..11 all hold negative infinity.
    hal::fpu::experimental::transfer<move::Transfer<move::SrcA, move::Dst> {
        .from_row = SRCA_NEG_INF_ROW, .to_row = DST_ROW, .number_of_rows = move::rows::One, .address_modifier = ADDR_MOD}>();
    // SrcB face 1, block HALF (8 rows) -> SrcA face 0: two MOVB2A
    hal_lib::move<move::Span<move::SrcB, move::SrcA> {
        .from_row = move::face(1).row(BLOCK_WIDTH * HALF), .to_row = move::face(0).row(0), .rows = move::rows::Eight, .address_modifier = ADDR_MOD}>();
    gate_src_reset();
    constexpr hal::Operation gmpool = hal_lib::reduce_pool(PoolType::MAX, p_setrwc::CLR_NONE, ADDR_MOD, DST_ROW);
    hal::run(gmpool);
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
    // Row gap between the first-block and second-block maxima of a face.
    constexpr std::uint32_t ROW_STRIDE = 4;
    constexpr std::uint32_t face       = G * FACE_R_DIM;
    constexpr std::uint32_t out        = TILE_NUM_FACES * FACE_R_DIM + face; // Same face of the next BF16 DST tile.
    // Face G as four MOVD2B: Dst rows face..face + 15 to SrcB rows 16..31.
    hal::fpu::MatrixUnit.transfer<move::Span<move::Dst, move::SrcB> {
        .from_row = face, .to_row = move::face(1).row(0), .rows = move::rows::Face, .address_modifier = ADDR_MOD}>();
    gate_src_reset();
    hal::tensix_registers::SrcB.transpose();
    gate_src_reset();
    pool_half<0 /*HALF*/, out>();
    pool_half<1 /*HALF*/, out + ROW_STRIDE>();
}

/**
 * @brief Write even-block maxima for output row P at its left-face DST row and odd-block maxima 16 rows below.
 *
 * @tparam P: Output row, 0 through 7.
 */
template <std::uint32_t P>
inline void pool_output_row()
{
    constexpr std::uint32_t left = sfpu::block_max8::face_row_address(P);
    load_logical_row<P, 0 /*U*/>();
    load_logical_row<P, 1 /*U*/>();
    load_logical_row<P, 2 /*U*/>();
    load_logical_row<P, 3 /*U*/>();
    gate_src_reset();
    hal::tensix_registers::SrcB.transpose();
    gate_src_reset();
    pool_half<0 /*HALF*/, left>();
    pool_half<1 /*HALF*/, left + FACE_R_DIM>();
}

// Expand over output rows at compile time so every DST row address is an instruction immediate.
template <std::uint32_t... P>
inline void pool_all(std::integer_sequence<std::uint32_t, P...>)
{
    (pool_output_row<P>(), ...);
}

template <std::uint32_t... P>
inline void gather_all(std::integer_sequence<std::uint32_t, P...>)
{
    (hal::fpu::MatrixUnit.transfer<dest_row_to_srcb<move::face(1).row(P), sfpu::block_max8::face_row_address(P)>>(), ...);
    (hal::fpu::MatrixUnit.transfer<dest_row_to_srcb<move::face(1).row(ODD_ROWS + P), sfpu::block_max8::face_row_address(P) + FACE_R_DIM>>(), ...);
}

/**
 * @brief Prepare the FPU moves on the tile at the DST base and return the caller's Src zero flag for @ref finish_moves.
 */
template <typename = void>
inline std::uint32_t start_moves()
{
    namespace sync = hal::sync;

    LLK_ASSERT(
        math::src_zero_flag_srca_fmt == to_underlying(DataFormat::Float16_b) && math::src_zero_flag_srcb_fmt == to_underlying(DataFormat::Float16_b),
        "FPU block max8 requires Float16_b SrcA and SrcB");
    // MOVD2B does not wait for SrcB, and MOVB2A does not wait for SrcA. Drain math first so that a
    // pending SETRWC(CLR_AB) bank flip lands before the bank-validity check.
    sync::wait::stall<
        sync::StallTarget::Math,
        sync::StallCondition::SfpuIdle | sync::StallCondition::MathIdle | sync::StallCondition::SrcAValid | sync::StallCondition::SrcBValid>();
    // Keep exponent-zero BF16 bit patterns intact through the moves, as transpose_dest does. Save the
    // caller's flag first: a following matmul asserts the operand default, while a copy_init caller keeps it set.
    const std::uint32_t saved_zero_flag = math::src_zero_flag_hw;
    ckernel::math::_configure_preserve_zero_flag_state_();
    return saved_zero_flag;
}

/**
 * @brief Release SrcA/SrcB and restore the Src zero flag that @ref start_moves returned.
 *
 * @param saved_zero_flag: Value of math::src_zero_flag_hw that @ref start_moves saved. 0xff means that
 *        the flag state is unknown, so it is invalidated instead of restored.
 */
template <typename = void>
inline void finish_moves(std::uint32_t saved_zero_flag)
{
    namespace rwc = hal::counters::rwc;

    // SET_ABD also returns the DST row counter to zero.
    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}>();
    // Restore the caller's flag so the next op needs no re-init. An unknown saved value stays unknown.
    if (saved_zero_flag == 0xff)
    {
        math::_invalidate_src_zero_flag_state_();
    }
    else
    {
        ckernel::math::_configure_src_zero_flag_(saved_zero_flag != 0);
    }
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
template <typename = void>
inline void _llk_math_block_max8_fpu_(std::uint32_t dst_index, std::uint32_t valid_scores)
{
    namespace sync = hal::sync;

    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    hal_lib::reset_counters_abd_f();
    if (valid_scores < TILE_R_DIM * TILE_C_DIM)
    {
        sync::wait::stall<sync::StallTarget::Sfpu, sync::StallCondition::MathIdle>();
        sfpu::_calculate_block_max8_mask_(valid_scores);
    }
    const std::uint32_t saved_zero_flag = block_max8_gmpool::start_moves();

    block_max8_gmpool::pool_all(std::make_integer_sequence<std::uint32_t, block_max8_gmpool::OUTPUT_ROWS> {});

    block_max8_gmpool::gather_all(std::make_integer_sequence<std::uint32_t, block_max8_gmpool::OUTPUT_ROWS> {});
    block_max8_gmpool::gate_src_reset();
    hal::fpu::MatrixUnit.transfer<block_max8_gmpool::gathered_maxima_to_dest>();
    block_max8_gmpool::finish_moves(saved_zero_flag);

    // Rows 0..7 hold even-block maxima in every lane; odd lanes (address + 2) come from rows 8..15.
    sync::wait::stall<sync::StallTarget::Sfpu, sync::StallCondition::MathIdle>();
    TTI_SFPLOAD(p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, block_max8_gmpool::ODD_ROWS + 2);
    TTI_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD_7, 0 + 2);
    TTI_SFPLOAD(p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, block_max8_gmpool::ODD_ROWS + 4 + 2);
    TTI_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD_7, 4 + 2);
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

    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    hal_lib::reset_counters_abd_f();
    const std::uint32_t saved_zero_flag = start_moves();
    pool_face_out_of_place<0 /*G*/>();
    pool_face_out_of_place<1 /*G*/>();
    pool_face_out_of_place<2 /*G*/>();
    pool_face_out_of_place<3 /*G*/>();
    finish_moves(saved_zero_flag);
}

} // namespace ckernel
