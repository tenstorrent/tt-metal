// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// kwalk_issue_rate bench: the math (and unpack) issue of ONE subblock pass of the g1_minimal_matmul_split K-walk.
// KV selects the variant (compile-time define):
//   0 base       faithful copy of kw::math_call (op today): per tile and phase replay(15) + RISC MVMUL, per row
//                end a SETRWC (clear the reused operand; SET_ABD_F on the pass's last row).
//   1 abl_unpack ablation: the base instruction stream with every src clear dropped, the unpacker fills SrcA/SrcB
//                once -> pure math issue time (wrong numbers by design).
//   2 abl_math   ablation: one MVMUL per output tile (with the base's clears / addr mods) -> unpack-bound time
//                (wrong numbers by design).
//   3 fold       base, with the row-end SETRWC folded into the row's last MVMUL (CLR_AB), as the stock row MOP does.
//   4 rep32      fold + one replay that covers the whole tile (HiFi2: 15 + PHASE + 15 + ADVANCE = 32 entries,
//                recorded at replay slot 0): one RISC instruction per non-last tile.
//   5 rowmop_k   STOCK API: matmul_block_k<row_mop = true> (Blackhole row MOP + K steps, tt-llk #65115): per pass
//                one DEST offset write and one MOP per K step (reuse row as the MOP's outer loop, phases inner).
//   6 abl_unpack_rep32  ablation: rep32's stream without clears (pure math issue of rep32).
//   7 abl_unpack_mop    ablation: a row MOP without clears (pure math issue of the MOP).
//   8 fold_nodst fold, and pass_begin drops its DEST offset write (SETC16): tile_regs_commit's dest_section_flip
//                has already written the same value (the acquired half's base = tile 0).
//   9 abl_nodrain UNSAFE ablation (upper bound only): fold_nodst + a commit with no STALLWAIT on the math pipe (the
//                SEMPOST and the DEST offset flip issue behind in-flight MVMULs) -> the cost of the per-pass drain.
//
// RAW-LLK (bench only): bypasses compute_kernel_lib::matmul_block / _llk_math_matmul_ for the same reason as the op's
// kw::math_call (per-tile SETC16); the candidates differ only in how the identical MVMUL stream is issued.

#include <cstdint>
#include "api/compute/matmul.h"

#ifndef KV
#define KV 0
#endif

namespace kv {

constexpr uint32_t variant = KV;
constexpr bool abl_unpack = KV == 1 || KV == 6 || KV == 7;

template <uint32_t rt, uint32_t ct>
struct Walk {
    static constexpr bool reuse_a = ct >= rt;
    static constexpr uint32_t t_dim = reuse_a ? rt : ct;
    static constexpr uint32_t rut_dim = reuse_a ? ct : rt;
};

#ifdef TRISC_MATH
constexpr uint32_t mm_phases = to_underlying(MATH_FIDELITY) == 0 ? 1 : to_underlying(MATH_FIDELITY);
constexpr uint8_t AM_ADVANCE = ADDR_MOD_3;  // next tile: dest cr += 64, dest = cr
constexpr uint8_t AM_RESET = ADDR_MOD_6;    // last tile of the pass: every counter cleared
constexpr uint8_t AM_PHASE = ADDR_MOD_7;    // HiFi phase end: back to the tile base, next phase

ALWI void set_addrmods() {
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(AM_ADVANCE);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(AM_RESET);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(AM_PHASE);
}

// The stock 32x32 (no transpose) per-phase MVMUL body: the first 15 MVMULs of the stock replay buffer.
ALWI void mm15() {
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
}

// rep32: the replay buffer (slot 0) holds up to two phases. 1 phase: 15 + ADVANCE (16). 2 phases: 15 + PHASE + 15 +
// ADVANCE (32). 3/4 phases: 15 + PHASE + 15 + PHASE (32), the tile's last MVMUL from the RISC.
constexpr uint32_t rep_len = mm_phases == 1 ? 16 : 32;

template <uint32_t clr_tile>
ALWI void record_rep32() {
    load_replay_buf(0, rep_len, [] {
        mm15();
        if constexpr (mm_phases == 1) {
            TTI_MVMUL(abl_unpack ? p_setrwc::CLR_NONE : clr_tile, 0, AM_ADVANCE, 0);
        } else {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, AM_PHASE, 0);
            mm15();
            if constexpr (mm_phases == 2) {
                TTI_MVMUL(abl_unpack ? p_setrwc::CLR_NONE : clr_tile, 0, AM_ADVANCE, 0);
            } else {
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, AM_PHASE, 0);
            }
        }
    });
}

// abl_unpack_mop: a row MOP (outer = reuse row tiles, inner = phases) with no src clears.
template <uint32_t rt, uint32_t ct>
ALWI void program_mop_noclr() {
    using W = Walk<rt, ct>;
    load_replay_buf(ckernel::math::replay_buf_offset, 15, [] { mm15(); });
    ckernel_template tmp(
        W::rut_dim,
        mm_phases,
        lltt::replay_insn(ckernel::math::replay_buf_offset, 15),
        TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, AM_PHASE, 0));
    tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, AM_ADVANCE, 0));
    tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, AM_RESET, 0));
    tmp.program();
}

static bool pass_throttled = false;

template <uint32_t rt, uint32_t ct>
ALWI void rearm(uint32_t in0_cb, uint32_t in1_cb) {
    if constexpr (variant == 5) {
        return;  // matmul_block_k re-inits itself
    }
    llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb, in1_cb, 0, ct, rt);
    set_addrmods();
    using W = Walk<rt, ct>;
    constexpr uint32_t clr_tile = W::reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B;
    if constexpr (variant == 4 || variant == 6) {
        record_rep32<clr_tile>();
    }
    if constexpr (variant == 7) {
        program_mop_noclr<rt, ct>();
    }
}

template <uint32_t rt, uint32_t ct>
ALWI void pass_begin(uint32_t in0_cb, uint32_t in1_cb) {
    if constexpr (variant == 5) {
        return;
    }
    const bool thr = (*throttle_ptr % 2) != 0;
    if (!thr && throttled_mop_status != 0) {
        rearm<rt, ct>(in0_cb, in1_cb);
        throttled_mop_status = 0;
    }
    pass_throttled = thr;
    if (!thr && variant != 8 && variant != 9) {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    }
}

// One K step of one pass (variants 0, 1, 2, 3, 4, 6, 7).
template <uint32_t rt, uint32_t ct>
ALWI void math_call(uint32_t in0_cb, uint32_t in1_cb) {
    using W = Walk<rt, ct>;
    if (pass_throttled) {
        matmul_block_math_dynamic_throttle(in0_cb, in1_cb, 0, 0, ct, rt);
        return;
    }
    constexpr uint32_t clr_tile = abl_unpack ? p_setrwc::CLR_NONE : (W::reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B);
    constexpr uint32_t clr_row = abl_unpack ? p_setrwc::CLR_NONE : (W::reuse_a ? p_setrwc::CLR_B : p_setrwc::CLR_A);
    constexpr uint32_t clr_both = abl_unpack ? p_setrwc::CLR_NONE : p_setrwc::CLR_AB;
    if constexpr (variant == 7) {
#pragma GCC unroll 8
        for (uint32_t t = 0; t < W::t_dim; ++t) {
            ckernel_template::run();  // t_dim == 1 only in the bench (the MOP's last op resets)
        }
        return;
    }
#pragma GCC unroll 8
    for (uint32_t t = 0; t < W::t_dim; ++t) {
        const bool last_row = t + 1 == W::t_dim;
#pragma GCC unroll 8
        for (uint32_t u = 0; u < W::rut_dim; ++u) {
            const bool row_end = u + 1 == W::rut_dim;
            if constexpr (variant == 2) {  // abl_math: one MVMUL per output tile
                if (row_end) {
                    TTI_MVMUL(p_setrwc::CLR_AB, 0, last_row ? AM_RESET : AM_ADVANCE, 0);
                } else {
                    TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
                }
                continue;
            }
            if constexpr (variant == 4 || variant == 6) {  // whole-tile replay
                if constexpr (mm_phases <= 2) {
                    if (!row_end) {
                        lltt::replay(0, rep_len);
                        continue;
                    }
                    lltt::replay(0, rep_len - 1);
                } else {
                    lltt::replay(0, 32);
                    lltt::replay(0, mm_phases == 4 ? 31 : 15);
                    if (!row_end) {
                        TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
                        continue;
                    }
                }
                TTI_MVMUL(clr_both, 0, last_row ? AM_RESET : AM_ADVANCE, 0);
                continue;
            }
            for (uint32_t p = 0; p + 1 < mm_phases; ++p) {
                lltt::replay(ckernel::math::replay_buf_offset, 15);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, AM_PHASE, 0);
            }
            lltt::replay(ckernel::math::replay_buf_offset, 15);
            if constexpr (variant == 3 || variant == 8 || variant == 9) {  // fold: the row-end SETRWC rides the row's
                                                                           // last MVMUL
                if (row_end) {
                    TTI_MVMUL(clr_both, 0, last_row ? AM_RESET : AM_ADVANCE, 0);
                } else {
                    TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
                }
                continue;
            }
            // base (0) and abl_unpack (1): the op's kw::math_call
            if (row_end && last_row) {
                TTI_MVMUL(clr_tile, 0, AM_RESET, 0);
            } else {
                TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
            }
        }
        if constexpr (variant != 2 && variant != 3 && variant != 4 && variant != 6 && variant != 8 && variant != 9) {
            if (last_row) {
                TTI_SETRWC(clr_row, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
            } else {
                TTI_SETRWC(clr_row, 0, 0, 0, 0, 0);
            }
        }
    }
}

// variant 9: tile_regs_commit's math half without the drain stalls (measurement only).
ALWI void commit_nostall() {
    TTI_SEMPOST(semaphore::t6_sem(semaphore::MATH_PACK));
    math_sync_tile_dst_index = 0;
    update_dest_offset_id();
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base());
}

ALWI void finish() {
    if constexpr (abl_unpack) {
        TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    }
}
#endif

}  // namespace kv
