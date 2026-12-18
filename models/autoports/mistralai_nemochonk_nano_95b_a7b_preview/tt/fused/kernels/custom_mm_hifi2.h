// SPDX-License-Identifier: Apache-2.0
// custom_mm at HiFi2 (MATH thread), for the DefaultSplitAcc layout and full [32, 32] in1 tiles: the stock
// custom_mm (tt-llk experimental/llk_math_custom_mm.h) is LoFi only, which multiplies only the high bits of the SrcA
// operand (the weight). BF16-checkpoint weights (GDP, gate, routed up/down, LM head) need the second fidelity phase.
//
// Every MVMUL of the stock sequence becomes a pair: phase 0 with ADDR_MOD_7 (no register increments, fidelity + 1),
// then phase 1 with the stock address mod plus a fidelity clear. The non-MVMUL instructions after a pair (MOVD2B,
// ELWADD) run with the fidelity counter at 0 or 1 -- it does not affect them -- and every pair's second MVMUL and both
// ELWADDs clear it, so each pair starts at phase 0. The SFPU epilogue reprograms ADDR_MOD_7 (its NOP mod) and may
// advance the counter: call hifi2_reinit() after an SFPU op and before the next matmul (reset_fidelity() resets the
// counter alone).
//
// Unpack and pack are unchanged (the stock custom_mm_block init/unpack calls); only the MATH init and execute differ.
#pragma once

#if defined(TRISC_MATH)
#include "experimental/llk_math_custom_mm.h"
#include "llk_math_common_api.h"

namespace ncf_mm {

using namespace ckernel;

template <bool transpose>
inline void hifi2_addrmod() {
    constexpr CustomMmDestLayout layout = CustomMmDestLayout::DefaultSplitAcc;
    constexpr std::uint8_t A0_SRCA = transpose ? 32 : 16;
    constexpr std::uint8_t A1_SRCA = transpose ? (64 - 16) : 16;
    constexpr std::uint16_t A1_DEST = 1024 - 8;
    constexpr std::uint8_t A2_DEST = custom_mm_tile_rows(layout);
    addr_mod_t{
        .srca = {.incr = A0_SRCA, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 16, .clr = 0, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_0);
    addr_mod_t{
        .srca = {.incr = A1_SRCA, .clr = 0, .cr = 0},
        .srcb = {.incr = 16, .clr = 0, .cr = 0},
        .dest = {.incr = A1_DEST, .clr = 0, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_1);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = A2_DEST, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_2);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 1, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_4);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 32, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_5);
    addr_mod_t{
        .srca = {.incr = 16, .clr = 0, .cr = 0},
        .srcb = {.incr = 16, .clr = 0, .cr = 0},
        .dest = {.incr = 16, .clr = 0, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_6);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(ADDR_MOD_7);
}

constexpr std::uint32_t hifi2_replay_len(std::uint32_t face_r_dim) { return face_r_dim == 8 ? 15 : 13; }

inline void hifi2_mop(const std::uint32_t r, const std::uint32_t ct_dim) {
    load_replay_buf(ckernel::math::replay_buf_offset, hifi2_replay_len(r), [r] {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_7, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // F0 @ F0 => 0
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_7, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);  // F0 @ F1 => 16
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_7, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // F1 @ F2 => 8
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_7, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);  // F1 @ F3 => 24 (finalization)
        TTI_MOVD2B(0, 32, ADDR_MOD_5, p_movd2a::MOV_4_ROWS, 0 + 8);
        TTI_MOVD2B(0, 16, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8);
        if (r == 8) {
            TTI_MOVD2B(0, 0 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 0 + 8 + 4);
            TTI_MOVD2B(0, 16 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8 + 4);
        }
        TTI_ZEROSRC(0, 1, 0, 1);
        TTI_ELWADD(0, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_6, 0);
        TTI_ELWADD(1, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0);
    });
    // MOP: per output tile the first 3 pairs + the 4th pair's phase 0 (replay), then its phase 1 (end op)
    const std::uint32_t base = lltt::replay_insn(ckernel::math::replay_buf_offset + 0, 7);
    const std::uint32_t end_tile = TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_2, 0);
    const std::uint32_t end_block = TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
    ckernel_template tmp = ckernel_template(1, ct_dim, base, end_tile);
    tmp.set_last_inner_loop_instr(end_block);
    tmp.set_last_outer_loop_instr(end_block);
    tmp.program();
}

inline void reset_fidelity() { TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_F); }

// After custom_mm_block_init[_short]<transpose, DefaultSplitAcc> (which sets up unpack and pack): reprogram the math
// address mods, replay buffer and MOP for HiFi2.
template <bool transpose>
inline void hifi2_init(const std::uint32_t in0_cb, const std::uint32_t ct_dim) {
    const std::uint32_t r = get_operand_face_r_dim(get_operand_id(in0_cb));
    hifi2_addrmod<transpose>();
    hifi2_mop(r, ct_dim);
    math::reset_counters(p_setrwc::SET_ABD_F);
}

// Address mods only (after an SFPU op reprogrammed ADDR_MOD_7 / 6); the replay buffer and MOP are untouched by them.
template <bool transpose>
inline void hifi2_reinit() {
    hifi2_addrmod<transpose>();
    reset_fidelity();
}

// _llk_math_custom_mm_ with the HiFi2 replay length (DefaultSplitAcc, 4-face in1)
template <bool finalize>
inline void hifi2_block(const std::uint32_t in0_cb, const std::uint32_t dst_index, const std::uint32_t kt_dim,
                        const std::uint32_t ct_dim) {
    const std::uint32_t r = get_operand_face_r_dim(get_operand_id(in0_cb));
    const std::uint32_t len = hifi2_replay_len(r);
    constexpr std::uint32_t tile_rows = custom_mm_tile_rows(CustomMmDestLayout::DefaultSplitAcc);
    constexpr DstTileShape shape = tile_rows == 16 ? DstTileShape::Tile16x16
                                   : (tile_rows == 32 ? DstTileShape::Tile32x16 : DstTileShape::Tile32x32);
    math::set_dst_write_addr<shape, UnpackDestination::SrcRegs>(dst_index);
    for (std::uint32_t i = 0; i < kt_dim - 1; i++) {
        TTI_MOP(1, 0, 0);
    }
    if constexpr (finalize) {
        for (std::uint32_t i = 0; i < ct_dim - 1; i++) {
            lltt::replay(ckernel::math::replay_buf_offset, len);
        }
        lltt::replay(ckernel::math::replay_buf_offset, len - 1);
        TTI_ELWADD(3, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_3, 0);
    } else {
        TTI_MOP(1, 0, 0);
    }
}


// ---------------------------------------------------------------- phase-major variant (Default layout math)
// The pair variant above issues the two phases of one face product back to back on the same DEST rows. This one
// runs a tile's 4 face MVMULs in phase 0, returns SrcA/SrcB to the tile start and DEST to the tile base (ADDR_MOD_4,
// fidelity + 1), then the same 4 in phase 1, like the stock HiFi matmul. It uses the non-split Default layout
// (face products of the second k-face accumulate on the rows of the first, no finalization), which packs exactly as
// DefaultSplitAcc: the pack init of the job's custom_mm_block_init stays valid.
template <bool transpose>
inline void pm_addrmod() {
    constexpr std::uint8_t A0_SRCA = transpose ? 32 : 16;
    constexpr std::uint8_t A1_SRCA = transpose ? (64 - 16) : 16;
    addr_mod_t{
        .srca = {.incr = A0_SRCA, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 16, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);
    addr_mod_t{
        .srca = {.incr = A1_SRCA, .clr = 0, .cr = 0},
        .srcb = {.incr = 16, .clr = 0, .cr = 0},
        .dest = {.incr = 1024 - 16, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_1);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_2);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 1, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(ADDR_MOD_4);
}

inline void pm_mop(const std::uint32_t ct_dim) {
    load_replay_buf(ckernel::math::replay_buf_offset, 7, [] {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // phase 0: F0 @ F0 => 0
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);  //          F0 @ F1 => 16
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  //          F1 @ F2 => 0
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);  //          F1 @ F3 => 16, back to the tile start, phase 1
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // phase 1
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    });
    const std::uint32_t base = lltt::replay_insn(ckernel::math::replay_buf_offset + 0, 7);
    const std::uint32_t end_tile = TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_2, 0);
    const std::uint32_t end_block = TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
    ckernel_template tmp = ckernel_template(1, ct_dim, base, end_tile);
    tmp.set_last_inner_loop_instr(end_block);
    tmp.set_last_outer_loop_instr(end_block);
    tmp.program();
}

template <bool transpose>
inline void pm_init(const std::uint32_t ct_dim) {
    pm_addrmod<transpose>();
    pm_mop(ct_dim);
    math::reset_counters(p_setrwc::SET_ABD_F);
}

template <bool transpose>
inline void pm_reinit() {
    pm_addrmod<transpose>();
    reset_fidelity();
}

inline void pm_block(const std::uint32_t dst_index, const std::uint32_t kt_dim) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    for (std::uint32_t i = 0; i < kt_dim; i++) {
        TTI_MOP(1, 0, 0);
    }
}

}  // namespace ncf_mm
#endif
