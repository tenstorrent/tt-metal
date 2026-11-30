// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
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
#include "llk_math_mm_throttle_pad.h"

using namespace ckernel;
using namespace ckernel::math;

// CUSTOM_MM
// Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
// in0 tile shape: [{1, 2, 4, 8}, 32]
// in1 tile shape: [32, 32]
// rt_dim: 1
// ct_dim: any integer from 1 to 16
// kt_dim: any integer from 1 to 256 (inclusive)
// fidelity: LoFi only
// throttle: not supported

template <bool transpose, bool split_acc, bool dense_packing>
inline void custom_mm_configure_addrmod()
{
    constexpr std::uint8_t ADDR_MOD_0_SRCA_INCR  = transpose ? 32 : 16;
    constexpr std::uint8_t ADDR_MOD_1_SRCA_INCR  = transpose ? (64 - 16) : 16;
    constexpr std::uint16_t ADDR_MOD_1_DEST_INCR = split_acc ? (1024 - 8) : (1024 - 16);
    constexpr std::uint8_t ADDR_MOD_2_DEST_INCR  = dense_packing ? 32 : 64;

    addr_mod_t {
        .srca = {.incr = ADDR_MOD_0_SRCA_INCR, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 16, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0); // Move to the next face in width dimension, if transpose that is face 2 instead of face 1

    addr_mod_t {
        .srca = {.incr = ADDR_MOD_1_SRCA_INCR, .clr = 0, .cr = 0},
        .srcb = {.incr = 16, .clr = 0, .cr = 0},
        .dest = {.incr = ADDR_MOD_1_DEST_INCR, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_1); // Move to the next face in inner dimension, if transpose that is face 1 instead of face 2,
                          // if split_acc next inner dim is stored at rows 8 and 24 instead of 0 and 16

    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = ADDR_MOD_2_DEST_INCR, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_2); // Move to the next tile in width dimension,
                          // if dense_packing next tile starts at row 32 instead of 64

    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 1, .cr = 0},
    }
        .set(ADDR_MOD_3); // Move to the next inner dimension, resets everything

    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_4); // Last MVMUL if finalization enabled, resets SrcA and SrcB,
                          // moves Dest to the beginning of the just multiplied tile

    addr_mod_t {
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 32, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_5); // Move SrcB to 32 in preparation for finalization ELWADD

    addr_mod_t {
        .srca = {.incr = 16, .clr = 0, .cr = 0},
        .srcb = {.incr = 16, .clr = 0, .cr = 0},
        .dest = {.incr = 16, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_6); // Move to next face in all three regs, used for final accumulation

    addr_mod_t {
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_7); // NOP, has to be ADDR_MOD_7 to match with address mods configured in silu
                          // for fusing matmul and activation
}

inline void custom_mm_emit_finalize_tail(const std::uint32_t operandB_face_r_dim, const bool last_tile)
{
    // Move the 4 rows of the F0 split partial to rows 32+ of SrcB for finalization
    TTI_MOVD2B(0, 32, ADDR_MOD_5, p_movd2a::MOV_4_ROWS, 0 + 8);
    // Move the 4 rows of the F1 split partial to rows 48+ of SrcB for finalization
    TTI_MOVD2B(0, 16, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8);

    // Move lower 4 rows if they exist
    if (operandB_face_r_dim == 8)
    {
        TTI_MOVD2B(0, 0 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 0 + 8 + 4);
        TTI_MOVD2B(0, 16 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8 + 4);
    }

    // Zero SrcA as it is not reused and we need to add zero to split partials in SrcB
    TTI_ZEROSRC(0, 1, 0, 1);

    // F0 partial in dest + F0 split partial in SrcB (row 32) => final F0 in dest
    TTI_ELWADD(0, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_6, 0);
    // F1 partial in dest + F1 split partial in SrcB (row 48) => final F1 in dest
    if (last_tile)
    {
        TTI_ELWADD(3, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_3, 0);
    }
    else
    {
        TTI_ELWADD(1, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0);
    }
}

template <bool split_acc>
inline void custom_mm_configure_mop([[maybe_unused]] const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim)
{
    constexpr std::uint32_t mvmul_replay_len = llk_mm_throttle_enabled<1>() ? llk_mm_throttle_3mvmul_replay_len() : 3;

    if constexpr (llk_mm_throttle_enabled<1>())
    {
        // When throttled, record only the interleaved 3-MVMUL sequence into the FPU replay buffer (up to 15 slots at
        // level 6); the once-per-ct_dim finalize tail is emitted inline in _llk_math_custom_mm_.
        load_replay_buf(ckernel::math::replay_buf_offset, mvmul_replay_len, [] { llk_mm_throttle_emit_3mvmul_sequence(); });
    }
    else
    {
        const std::uint32_t replay_buf_len = operandB_face_r_dim == 8 ? 11 : 9;

        load_replay_buf(
            ckernel::math::replay_buf_offset,
            replay_buf_len,
            [operandB_face_r_dim]
            {
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // F0 @ F0 => 0
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0); // F0 @ F1 (F2 if transpose) => 16
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // F1 @ F2 (F1 if transpose) => 0 (8 if split_acc)

                // Finalization phase
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0); // F1 @ F3 => 16 (24 if split_acc) (clear none,
                                                                 // as both SrcA and SrcB banks are required for finalization)

                // We will exploit AddDst for finalization to calculate:
                // Dst = partial (in dest) + (split partial (moved to SrcB) + 0 (zeroed SrcA))
                // This way we avoid additional set of moves and move only one set of partials to SrcB
                // We have to move them to SrcB as we have to zero out the other Src register
                // and that can only be SrcA as it is not reused
                // Since we are going to keep reusing SrcB,
                // we have to move partials in lower half of SrcB as upper half contains inputs that are being reused

                // Move the 4 rows of the F0 split partial to rows 32+ of SrcB for finalization
                TTI_MOVD2B(0, 32, ADDR_MOD_5, p_movd2a::MOV_4_ROWS, 0 + 8);
                // Move the 4 rows of the F1 split partial to rows 48+ of SrcB for finalization
                TTI_MOVD2B(0, 16, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8);

                // Move lower 4 rows if they exist
                if (operandB_face_r_dim == 8)
                {
                    TTI_MOVD2B(0, 0 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 0 + 8 + 4);
                    TTI_MOVD2B(0, 16 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8 + 4);
                }

                // Zero SrcA as it is not reused and we need to add zero to split partials in SrcB
                TTI_ZEROSRC(0, 1, 0, 1);

                // F0 partial in dest + F0 split partial in SrcB (row 32) => final F0 in dest
                TTI_ELWADD(0, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_6, 0);
                // F1 partial in dest + F1 split partial in SrcB (row 48) => final F1 in dest (clear only SrcA as B is reused)
                TTI_ELWADD(1, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0);
            });
    }

    // Top 3 MVMUL instructions (with interleaved NOPs when throttled) from the replay buffer
    const std::uint32_t mvmul_base = lltt::replay_insn(ckernel::math::replay_buf_offset + 0, mvmul_replay_len);
    // F1 @ F3 => 16 (24 if split_acc) (clear only SrcA as SrcB is reused)
    const std::uint32_t mvmul_end_tile = TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_2, 0);
    // F1 @ F3 => 16 (24 if split_acc) (clear both SrcA and SrcB as this is the end if the block)
    const std::uint32_t mvmul_end_block = TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);

    // Mop runs a single inner dim, perform ct_dim tile multiplications while reusing a single SrcB bank
    // For all ct_dim iterations except the last we run 4 MVMULs from mvmul_base and mvmul_end_tile
    // (clearing only SrcA and moving to next output tile in Dest)
    // For the last ct_dim iteration we run 4 MVMULs from mvmul_base and mvmul_end_block
    // (clearing both SrcA and SrcB and moving back to the beginning of Dest for next inner dim)

    ckernel_template tmp = ckernel_template(1, ct_dim, mvmul_base, mvmul_end_tile);
    tmp.set_last_inner_loop_instr(mvmul_end_block);
    tmp.set_last_outer_loop_instr(mvmul_end_block);

    tmp.program();
}

/**
 * @brief Configure the math thread for custom_mm: programs address mods and the MVMUL MOP.
 *
 * @tparam transpose: Transpose in1 faces during the multiply.
 * @tparam split_acc: Accumulate into split DEST halves that the finalize pass merges.
 * @tparam dense_packing: Lay output tiles 32 DEST rows apart instead of 64.
 * @param operandB_face_r_dim: Face row count of in0 (SrcB), one of {1, 2, 4, 8}.
 * @param ct_dim: Number of output column tiles.
 * @note Establishes the operand-driven default Src zero-substitution state, which @ref _llk_math_custom_mm_ asserts
 *       under LLK asserts. Re-run this init after any math op that leaves the flag at keep (a copy init does).
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_custom_mm_init_.
 */
template <bool transpose = false, bool split_acc = false, bool dense_packing = false>
inline void _llk_math_custom_mm_init_(const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim = 1)
{
    custom_mm_configure_addrmod<transpose, split_acc, dense_packing>();
    custom_mm_configure_mop<split_acc>(operandB_face_r_dim, ct_dim);

    math::reset_counters(p_setrwc::SET_ABD_F);

    // A preceding datacopy leaves the Src zero flag at keep; MVMUL needs the operand-driven value.
    math::_configure_default_zero_flag_state_();
}

/**
 * @brief Run the custom_mm MVMUL MOP over kt_dim k-tiles into DEST.
 *
 * @tparam finalize: Merge the split accumulators at the end; must be false unless the init used split_acc.
 * @param operandB_face_r_dim: Face row count of in0 (SrcB), one of {1, 2, 4, 8}.
 * @param dst_index: DEST tile index to write.
 * @param kt_dim: Number of k-tiles to accumulate.
 * @param ct_dim: Number of output column tiles.
 * @note Call @ref _llk_math_custom_mm_init_ first, and again after any other math op (a copy init leaves the Src
 *       zero flag at keep).
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_custom_mm_.
 */
template <bool finalize = true>
inline void _llk_math_custom_mm_(
    const std::uint32_t operandB_face_r_dim, const std::uint32_t dst_index, const std::uint32_t kt_dim, const std::uint32_t ct_dim = 1)
{
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "custom_mm: Src zero-substitution flag does not hold the operand-driven value; an op between the init and "
        "this call left it at keep, so denormal Src operands would not be flushed");

    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

    // Run mop kt_dim - 1 times, the last inner dim is handled separately to choose whether to run finalization or not
    for (std::uint32_t i = 0; i < kt_dim - 1; i++)
    {
        TTI_MOP(1, 0, 0);
    }

    if constexpr (finalize)
    {
        if constexpr (llk_mm_throttle_enabled<1>())
        {
            constexpr std::uint32_t mvmul_replay_len = llk_mm_throttle_3mvmul_replay_len();
            for (std::uint32_t i = 0; i < ct_dim - 1; i++)
            {
                lltt::replay(ckernel::math::replay_buf_offset, mvmul_replay_len);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
                custom_mm_emit_finalize_tail(operandB_face_r_dim, false);
            }
            lltt::replay(ckernel::math::replay_buf_offset, mvmul_replay_len);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
            custom_mm_emit_finalize_tail(operandB_face_r_dim, true);
        }
        else
        {
            const std::uint32_t replay_buf_len = operandB_face_r_dim == 8 ? 11 : 9;
            // Run the full replay ct_dim - 1 times as it has the full finalization sequence for cases where SrcB is reused
            for (std::uint32_t i = 0; i < ct_dim - 1; i++)
            {
                lltt::replay(ckernel::math::replay_buf_offset, replay_buf_len);
            }
            // Run the full replay - the last ELWADD as it differs on the last ct_dim iteration and is issued directly after
            lltt::replay(ckernel::math::replay_buf_offset, replay_buf_len - 1);
            TTI_ELWADD(3, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_3, 0);
        }
    }
    else
    {
        // Just run another mop iteration if not finalizing
        TTI_MOP(1, 0, 0);
    }
}
