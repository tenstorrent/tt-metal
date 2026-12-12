// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "llk_assert.h"

using namespace ckernel;
using namespace ckernel::math;

// Math for one FlashMLA chunk with two 8-row Q tiles that share each K and V tile: the QK and OV matmuls of
// _llk_math_sdpa_custom_mm_ and _llk_math_sdpa_custom_mm_reuse_dest_srcb_ with a second Q tile.

// The QK and OV inits program ADDR_MOD_6 for their own strides. ADDR_MOD_6 is dest += 2 for every other SFPU op on
// this thread (_llk_math_hw_configure_ sets it), so each math function restores that invariant when it is done. Both
// inits run again before the next chunk's math, which reprograms the mode.
inline void _llk_math_sdpa_fused16_restore_addrmod6_()
{
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

/**
 * @brief Configure the math thread for @ref _llk_math_sdpa_fused16_qk_: programs the address mods and the MVMUL MOP.
 *        Per K tile: 4 MVMULs for Q0 into dest D, then 4 for Q1 into D + q_dst_stride.
 *
 * @tparam transpose: Transpose the K faces during the multiply.
 * @param ct_dim: Number of K tiles per row of scores (the chunk size).
 * @param q_dst_stride: DEST rows from the Q0 score tile to the Q1 score tile.
 * @note Establishes the operand-driven default Src zero-substitution state, as @ref _llk_math_sdpa_custom_mm_init_
 *       does. Nothing in the chunk changes the flag after this, so the OV MVMULs get it too.
 */
template <bool transpose>
inline void _llk_math_sdpa_fused16_qk_init_(const std::uint32_t ct_dim, const std::uint32_t q_dst_stride)
{
    constexpr std::uint32_t face_r_dim = 8;
    constexpr std::uint8_t srca0       = transpose ? 32 : 16;
    constexpr std::uint8_t srca1       = transpose ? (64 - 16) : 16;
    addr_mod_t {
        .srca = {.incr = srca0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = face_r_dim, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);
    addr_mod_t {
        .srca = {.incr = srca1, .clr = 0, .cr = 0},
        .srcb = {.incr = 16, .clr = 0, .cr = 0},
        .dest = {.incr = 1024 - face_r_dim, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_1);
    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 2 * face_r_dim, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_2);
    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 1, .cr = 0},
    }
        .set(ADDR_MOD_3);
    // Q0 -> Q1: SrcA back to face 0, SrcB to row 32, dest to the Q1 score tile.
    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 16, .clr = 0, .cr = 0},
        .dest = {.incr = static_cast<std::int16_t>(q_dst_stride - face_r_dim), .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_6);
    addr_mod_t {
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_7);

    load_replay_buf(
        ckernel::math::replay_buf_offset,
        7,
        []
        {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_6, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        });
    const std::uint32_t mvmul_base      = TT_OP_REPLAY(ckernel::math::replay_buf_offset, 7, 0, 0);
    const std::uint32_t mvmul_end_tile  = TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_2, 0);
    const std::uint32_t mvmul_end_block = TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
    ckernel_template tmp                = ckernel_template(1, ct_dim, mvmul_base, mvmul_end_tile);
    tmp.set_last_inner_loop_instr(mvmul_end_block);
    tmp.set_last_outer_loop_instr(mvmul_end_block);
    tmp.program();
    math::reset_counters(p_setrwc::SET_ABD_F);
    // A preceding datacopy leaves the Src zero flag at keep; MVMUL needs the operand-driven value.
    math::_configure_default_zero_flag_state_();
}

/**
 * @brief QK matmul of one chunk for both Q tiles into DEST. Clears the score tiles first, or with mask_chunk
 *        broadcasts the mask row that @ref _llk_unpack_AB_sdpa_fused16_qk_ unpacked into them.
 *
 * @param dst_index: DEST row of the Q0 score tile.
 * @param q_dst_stride: DEST rows from the Q0 score tile to the Q1 score tile.
 * @param kt_dim: Contraction length in tiles.
 * @param ct_dim: Number of K tiles per row of scores.
 * @param mask_chunk: Start from the mask instead of zero.
 * @param post: Post one FPU_SFPU token once the scores are in DEST.
 */
inline void _llk_math_sdpa_fused16_qk_(
    const std::uint32_t dst_index,
    const std::uint32_t q_dst_stride,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const bool mask_chunk,
    const bool post = true)
{
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dst_index + get_dest_buffer_base());
    if (mask_chunk)
    {
        // As _llk_math_sdpa_custom_mm_mask_dest_: SrcB row r fills dest rows 8r..8r+7, for both Q
        // tiles. Explicit offsets with ADDR_MOD_7 give the rows that ADDR_MOD_4 steps give there.
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCB_VLD);
#pragma GCC unroll 1
        for (std::uint32_t r = 0; r < ct_dim * 2; r++)
        {
            TT_MOVB2D(0, r, ADDR_MOD_7, p_movb2d::MOV_8_ROW_BRCST, r * 8);
            TT_MOVB2D(0, r, ADDR_MOD_7, p_movb2d::MOV_8_ROW_BRCST, q_dst_stride + r * 8);
        }
        TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD);
    }
    else
    {
        const std::uint32_t face0 = dst_index / 16;
        const std::uint32_t face1 = (dst_index + q_dst_stride) / 16;
        // ZEROACC's 16-row mode takes the DEST bank from (offset + block index), so with the offset at a score
        // region past row 512 an absolute block index clears 512 rows away, in the O blocks (tt-metal#53693).
        // Point the offset at the bank base and pass the block index within the bank, as the LLK clears do.
#pragma GCC unroll 1
        for (std::uint32_t i = 0; i < ct_dim; i++)
        {
            TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ((face0 + i) & ~31u) * 16 + get_dest_buffer_base());
            TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, (face0 + i) & 31);
            TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ((face1 + i) & ~31u) * 16 + get_dest_buffer_base());
            TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, (face1 + i) & 31);
        }
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dst_index + get_dest_buffer_base());
    }
#pragma GCC unroll 1
    for (std::uint32_t k = 0; k < kt_dim; k++)
    {
        TTI_MOP(1, 0, 0);
    }
    _llk_math_sdpa_fused16_restore_addrmod6_();
    if (post)
    {
        t6_semaphore_post<p_stall::MATH>(semaphore::FPU_SFPU);
    }
}

/**
 * @brief Configure the math thread for @ref _llk_math_sdpa_fused16_ov_: programs the address mods and the MVMUL
 *        replay program. SrcB rows 0-15 hold the Q0 score tile, 16-31 the Q1 score tile. Per V tile: 4 MVMULs into
 *        O0 at D, 4 into O1 at D + o_dst_stride.
 *
 * @param o_dst_stride: DEST rows from the Q0 output block to the Q1 output block.
 */
inline void _llk_math_sdpa_fused16_ov_init_(const std::uint32_t o_dst_stride)
{
    addr_mod_t {
        .srca = {.incr = 16, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 8, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);
    addr_mod_t {
        .srca = {.incr = 16, .clr = 0, .cr = 0},
        .srcb = {.incr = 8, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_1);
    addr_mod_t {
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_2);
    // End of a V tile: next V tile, Q0 output tile base + 16.
    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 16, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_3);
    // Q0 -> Q1: SrcA back to face 0, SrcB to row 16, dest to the Q1 output tile.
    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 8, .clr = 0, .cr = 0},
        .dest = {.incr = static_cast<std::int16_t>(o_dst_stride - 8), .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_5);
    // Inside the Q1 half: as ADDR_MOD_1, but dest goes back 8 rows (cr still holds the Q0 base).
    addr_mod_t {
        .srca = {.incr = 16, .clr = 0, .cr = 0},
        .srcb = {.incr = 8, .clr = 0, .cr = 0},
        .dest = {.incr = 1024 - 8, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_6);
    load_replay_buf(
        ckernel::math::replay_buf_offset,
        8,
        []
        {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_6, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, 0);
        });
}

/**
 * @brief OV matmul of one chunk for both Q tiles: moves each score tile pair from DEST into SrcB and multiplies it
 *        with the V tiles in SrcA. As _llk_math_sdpa_custom_mm_reuse_dest_srcb_ with signal_output = false.
 *
 * @tparam input_granularity: Score tiles per SFPU_FPU token.
 * @param src_index: DEST row of the Q0 score tile.
 * @param q_src_stride: DEST rows from the Q0 score tile to the Q1 score tile.
 * @param dst_index: DEST row of the Q0 output block.
 * @param kt_dim: Contraction length in tiles (score tiles per Q tile).
 * @param nt_dim: Number of V tiles.
 */
template <std::uint32_t input_granularity>
inline void _llk_math_sdpa_fused16_ov_(
    const std::uint32_t src_index, const std::uint32_t q_src_stride, const std::uint32_t dst_index, const std::uint32_t kt_dim, const std::uint32_t nt_dim)
{
    constexpr std::uint32_t SFPU_FPU     = ckernel::semaphore::UNPACK_MATH_DONE;
    const std::uint32_t dest_buffer_base = get_dest_buffer_base();
    // The SFPU_FPU wait below orders the P reads; waiting for an idle SFPU would also wait for the sums.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCB_VLD);
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < kt_dim; i++)
    {
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, src_index + i * 16 + dest_buffer_base);
        math::reset_counters(p_setrwc::SET_ABD_F);
        if (i % input_granularity == 0)
        {
            t6_semaphore_wait_on_zero<p_stall::STALL_MATH>(SFPU_FPU);
        }
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 0, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 0);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 4, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 4);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 8, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 8);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 12, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 12);
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, src_index + q_src_stride + i * 16 + dest_buffer_base);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 16, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 0);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 20, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 4);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 24, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 8);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 28, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 12);
        if (i % input_granularity == input_granularity - 1 || i == kt_dim - 1)
        {
            t6_semaphore_get<p_stall::MATH>(SFPU_FPU);
        }
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dst_index + dest_buffer_base);
#pragma GCC unroll 1
        for (std::uint32_t j = 0; j < nt_dim; j++)
        {
            TT_REPLAY(ckernel::math::replay_buf_offset, 8, 0, 0);
        }
    }
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD);
    _llk_math_sdpa_fused16_restore_addrmod6_();
}

/**
 * @brief Math half of the column-broadcast preamble: moves the 8 DEST rows at isrc (the max or the correction
 *        column) into SrcB. As _llk_math_sdpa_bcast_col_srca_srcb_reuse_preamble_ without the wait for an idle SFPU:
 *        the SFPU runs on PACK here, and the SFPU_FPU token the caller takes is posted only after the SFPU wrote
 *        these values. The MOVD2Bs need the dummy SrcA/SrcB valid that the unpack half sets.
 *
 * @param isrc: DEST row of the stat column.
 */
inline void _llk_math_sdpa_fused16_bcast_preamble_(const std::uint32_t isrc)
{
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, isrc + get_dest_buffer_base());
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 0, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 0);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 4, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 4);
}
