// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "experimental/llk_custom_mm_common.h"

// custom_mm math at HiFi2: the four MVMULs of each output tile run at fidelity phase 0 and again at phase 1, into the
// same Dst rows. SrcA and SrcB are not unpacked again; the unpack side is tt-llk's custom_mm. Math thread only.
//
// The four MVMULs of one output tile, and what the address mode steps after each one:
//   1. ADDR_MOD_0, act F0 x weight F0: SrcA +16 (to weight F1), Dst +16 (next output face in width).
//   2. ADDR_MOD_1, act F0 x weight F1: SrcA +16 (to F2), SrcB +16 (to act F1, the second K half), Dst -8 (the
//      second K half gets its own Dst rows: the split accumulator).
//   3. ADDR_MOD_0, act F1 x weight F2: as 1.
//   4. act F1 x weight F3, then one of:
//      ADDR_MOD_2, end of a tile: SrcA and SrcB to 0, Dst to the next tile, fidelity phase to 0.
//      ADDR_MOD_3, end of a K step: SrcA, SrcB, Dst and fidelity phase to 0.
//      ADDR_MOD_4, end of phase 0: SrcA and SrcB to 0, Dst to the tile start, fidelity phase +1.
//      ADDR_MOD_5, before the finalize adds: SrcA to 0, SrcB to 32, Dst to the tile start, fidelity phase to 0.
// ADDR_MOD_0, 1, 6 and 7 are the tt-llk ones (custom_mm_configure_addrmod); this file rewrites 2, 3, 4 and 5.
//
// Compared to tt-llk (llk_math_custom_mm.h): ADDR_MOD_2 and 3 also clear the fidelity phase, 4 also steps it and
// no longer serves the finalize, and 5 also resets SrcA and Dst. In tt-llk the first MOVD2B of the finalize moved
// the SrcB counter to 32; here the last MVMUL did it, so that MOVD2B uses the zero-step ADDR_MOD_7. The replay
// buffer holds 8 MVMULs, so it is 4 instructions longer (13 or 15 of 16).

namespace ckernel
{

// Runs after tt-llk's custom_mm math init: reprograms ADDR_MOD_2..5, the replay buffer and the MOP for HiFi2.
// in0_face_r_dim: activation rows per face; ct_dim: output tiles in width. SplitAcc layouts only.
template <CustomMmDestLayout layout>
inline void _llk_math_custom_mm_hifi2_init_(const std::uint32_t in0_face_r_dim, const std::uint32_t ct_dim)
{
    static_assert(custom_mm_split_acc(layout), "custom_mm_hifi2: written for the SplitAcc layouts only");

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = custom_mm_tile_rows(layout), .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_2); // next tile in the width dimension, back to fidelity phase 0

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 1, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3); // next K step, resets everything, back to fidelity phase 0

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(ADDR_MOD_4); // back to the start of the tile in SrcA and Dst, next fidelity phase

    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        // The SrcB counter is 16 here (ADDR_MOD_1 stepped it by 16 in this phase), so a step of 16 gives 32.
        .srcb     = {.incr = 16, .clr = 0, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_5); // last MVMUL before the finalize adds: tile start, phase 0, SrcB counter at 32

    const std::uint32_t replay_buf_len = in0_face_r_dim == 8 ? 15 : 13;
    load_replay_buf(
        ckernel::math::replay_buf_offset,
        replay_buf_len,
        [in0_face_r_dim]
        {
            // Phase 0: implicit 1 and top 4 mantissa bits of the weight.
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
            // Phase 1: the next 5 mantissa bits of the weight, same faces, same Dst rows.
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);

            // Finalize, as in tt-llk: last MVMUL, then add the split partials. The SrcB counter is 32 from here on.
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
            TTI_MOVD2B(0, 0, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 0 + 8);   // F0 split partial to SrcB rows 32+
            TTI_MOVD2B(0, 16, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8); // F1 split partial to SrcB rows 48+
            if (in0_face_r_dim == 8)
            {
                TTI_MOVD2B(0, 0 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 0 + 8 + 4);
                TTI_MOVD2B(0, 16 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8 + 4);
            }
            TTI_ZEROSRC(0, 1, 0, 1);
            TTI_ELWADD(0, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_6, 0);
            TTI_ELWADD(1, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0);
        });

    // Seven MVMULs from the replay buffer, then the eighth, which ends the tile or the K step.
    const std::uint32_t mvmul_base      = TT_OP_REPLAY(ckernel::math::replay_buf_offset + 0, 7, 0, 0);
    const std::uint32_t mvmul_end_tile  = TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_2, 0);
    const std::uint32_t mvmul_end_block = TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
    ckernel_template tmp                = ckernel_template(1, ct_dim, mvmul_base, mvmul_end_tile);
    tmp.set_last_inner_loop_instr(mvmul_end_block);
    tmp.set_last_outer_loop_instr(mvmul_end_block);
    tmp.program();

    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
}

// Runs kt_dim K steps of the HiFi2 program into the ct_dim output tiles at dst_index; with finalize, the last step
// also adds the split partials. in0_face_r_dim and ct_dim must match the init.
template <CustomMmDestLayout layout, bool finalize>
inline void _llk_math_custom_mm_hifi2_(
    const std::uint32_t in0_face_r_dim, const std::uint32_t dst_index, const std::uint32_t kt_dim, const std::uint32_t ct_dim)
{
    const std::uint32_t replay_buf_len    = in0_face_r_dim == 8 ? 15 : 13;
    constexpr std::uint32_t tile_rows     = custom_mm_tile_rows(layout);
    constexpr DstTileShape dst_tile_shape = tile_rows == 16 ? DstTileShape::Tile16x16 : (tile_rows == 32 ? DstTileShape::Tile32x16 : DstTileShape::Tile32x32);
    ckernel::math::set_dst_write_addr<dst_tile_shape, UnpackDestination::SrcRegs>(dst_index);

    for (std::uint32_t i = 0; i < kt_dim - 1; i++)
    {
        TTI_MOP(1, 0, 0);
    }
    if constexpr (finalize)
    {
        // The first finalize ELWADD moves to the next face in SrcA, SrcB and Dst (+16). tt-llk's custom_mm programs
        // this ADDR_MOD_6 around its own finalize, not in its init, so it is set here and the dest += 2 invariant
        // restored after the last replay.
        addr_mod_t {.srca = {.incr = 16}, .srcb = {.incr = 16}, .dest = {.incr = 16}}.set(ADDR_MOD_6);
        for (std::uint32_t i = 0; i < ct_dim - 1; i++)
        {
            TT_REPLAY(ckernel::math::replay_buf_offset, replay_buf_len, 0, 0);
        }
        TT_REPLAY(ckernel::math::replay_buf_offset, replay_buf_len - 1, 0, 0);
        TTI_ELWADD(3, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_3, 0);
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    }
    else
    {
        TTI_MOP(1, 0, 0);
    }
}

} // namespace ckernel
