// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"

// More fidelity phases for sdpa_custom_mm with face_r_dim 8 and for the weighted head sum, in a kernel whose
// MATH_FIDELITY is LoFi. Every MVMUL is issued (phases - 1) times with ADDR_MOD_5, whose only step is phase + 1 (same
// rows, next bits), then once with its normal mode, which also sets the phase back to 0. Math thread only.
//
// Address modes (the tt-llk strides; only the fidelity clear and ADDR_MOD_5 are new):
//   ADDR_MOD_0: SrcA +32 (K face 0 to 2, or 1 to 3), Dst +8 (keys 16-31). Clears the phase.
//   ADDR_MOD_1: SrcA +48 (MVMUL reads SrcA & 0x30, so face 2 to 1), SrcB +16 (Q face 0 to 1), Dst -8. Clears.
//   ADDR_MOD_2: SrcA and SrcB to 0, Dst to the saved start + 16 (next output tile). Not issued here (ct_dim 1).
//   ADDR_MOD_3: the last MVMUL of a K tile and of the weighted head sum. All counters to 0. Clears the phase.
//   ADDR_MOD_5: moves no counter, fidelity phase +1. This is the hold MVMUL.
//   ADDR_MOD_6: the weighted head sum. SrcA +16 (qk face 0 to 1), Dst +8. Clears the phase. Set by
//     _llk_math_weighted_reduce_fidelity_ around its MVMULs, which restores the SFPU's dest += 2 invariant.
// ADDR_MOD_4 and ADDR_MOD_7 are not set in this file.

namespace ckernel
{

// The extra fidelity phases of one MVMUL: phases - 1 MVMULs that keep their addresses (ADDR_MOD_5) and step the phase.
template <std::uint32_t phases>
__attribute__((always_inline)) inline void _llk_math_fidelity_hold_()
{
    for (std::uint32_t i = 0; i + 1 < phases; ++i)
    {
        TTI_MVMUL(ckernel::p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
    }
}

// Reprograms the sdpa_custom_mm math side (face_r_dim 8, ct_dim 1) to run phases fidelity phases: the address modes
// above, a replay buffer of the held MVMULs and a one-step MOP. Runs after sdpa_custom_mm's own init.
template <bool transpose, std::uint32_t phases>
inline void _llk_math_sdpa_custom_mm_fidelity_init_()
{
    static_assert(phases >= 1 && phases <= 4, "1 to 4 fidelity phases");
    constexpr std::uint32_t face_r_dim           = 8;
    constexpr std::uint8_t ADDR_MOD_0_SRCA_INCR  = transpose ? 32 : 16;
    constexpr std::uint8_t ADDR_MOD_1_SRCA_INCR  = transpose ? (64 - 16) : 16;
    constexpr std::uint16_t ADDR_MOD_1_DEST_INCR = (1024 - face_r_dim);
    constexpr std::uint8_t ADDR_MOD_2_DEST_INCR  = 2 * face_r_dim;

    // The modes of sdpa_custom_mm_configure_addrmod and weighted_reduce_addrmod_init, plus the fidelity clear.
    addr_mod_t {
        .srca     = {.incr = ADDR_MOD_0_SRCA_INCR, .clr = 0, .cr = 0},
        .srcb     = {.incr = 0, .clr = 0, .cr = 0},
        .dest     = {.incr = face_r_dim, .clr = 0, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_0);
    addr_mod_t {
        .srca     = {.incr = ADDR_MOD_1_SRCA_INCR, .clr = 0, .cr = 0},
        .srcb     = {.incr = 16, .clr = 0, .cr = 0},
        .dest     = {.incr = ADDR_MOD_1_DEST_INCR, .clr = 0, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_1);
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = ADDR_MOD_2_DEST_INCR, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_2);
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 1, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3);
    // ADDR_MOD_6, the weighted head sum's mode, is programmed by _llk_math_weighted_reduce_fidelity_: the slot is
    // dest += 2 for every other SFPU op, so it is not left changed between calls.
    // Steps only the fidelity phase.
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 0, .cr = 0},
        .srcb     = {.incr = 0, .clr = 0, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 0},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(ADDR_MOD_5);

    // The three MVMULs of sdpa_custom_mm_configure_mop, each after its extra phases, then the extra phases of
    // the end instruction.
    constexpr std::uint32_t replay_buf_len = 4 * phases - 1;
    load_replay_buf(
        ckernel::math::replay_buf_offset,
        replay_buf_len,
        []
        {
            _llk_math_fidelity_hold_<phases>();
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            _llk_math_fidelity_hold_<phases>();
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            _llk_math_fidelity_hold_<phases>();
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            _llk_math_fidelity_hold_<phases>();
        });

    const std::uint32_t mvmul_base      = TT_OP_REPLAY(ckernel::math::replay_buf_offset, replay_buf_len, 0, 0);
    const std::uint32_t mvmul_end_block = TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
    ckernel_template tmp                = ckernel_template(1, 1, mvmul_base, mvmul_end_block);
    tmp.set_last_inner_loop_instr(mvmul_end_block);
    tmp.set_last_outer_loop_instr(mvmul_end_block);
    tmp.program();

    math::reset_counters(p_setrwc::SET_ABD_F);
}

// weighted_reduce_math_impl with phases fidelity phases: the weighted head sum into DEST slot dst_slot.
template <std::uint32_t phases>
inline void _llk_math_weighted_reduce_fidelity_(const std::uint32_t dst_slot = 0)
{
    constexpr std::uint32_t weighted_dest_slot_rows = 16;
    // The weighted head sum: SrcA +16 (qk face 0 to 1), Dst +8, clears the phase. Programmed here and the dest += 2
    // invariant restored after the last MVMUL.
    addr_mod_t {
        .srca     = {.incr = 16, .clr = 0, .cr = 0},
        .srcb     = {.incr = 0, .clr = 0, .cr = 0},
        .dest     = {.incr = 8, .clr = 0, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base() + dst_slot * weighted_dest_slot_rows);
    _llk_math_fidelity_hold_<phases>();
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_6, 0);
    _llk_math_fidelity_hold_<phases>();
    TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

} // namespace ckernel
