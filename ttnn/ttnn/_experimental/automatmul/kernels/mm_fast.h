// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul matmul inner loop for 32x32 activation tiles (Blackhole): one output row of ct tiles over a K-block.
// Unpack: the activation tile of each K step to SrcB (reused for the row), the row's ct weight tiles to SrcA, all
// addresses advanced by CFGSHIFTMASK inside one call (the LLK's matmul_block re-programs both addresses per call and,
// per weight tile, reads / adds / waits for the unpacker / writes the address register).
// Math: one MOP run per K step covers the whole row and all fidelity phases, walking Dst with address modifiers and
// returning to the row base at the end (the LLK runs one MOP per tile and rewrites the Dst offset before each).
// Measured on one core (resident operands, fp32 Dst): LoFi 16.1-16.6 cycles per 32x32x32 tile pair vs 17.3-18.3
// with matmul_block; HiFi2 32.1-32.6 vs 34.3-34.9; HiFi4 64.1 vs 66.3. 16 cycles is also the SrcA unpack time of one
// weight tile (any format), so LoFi is at the hardware floor.
#pragma once
#include <cstdint>
#ifndef AMM_IN0_PK
#define AMM_IN0_PK 0  // PK (DESIGN.md 2.102): 4 = the in0 tiles are four stacked 8-row pages (tile_walk_addrmod)
#endif
#ifdef TRISC_MATH
// lltt (the sfpi compiler's replay builtins): aa12bcf's ckernel.h included it, tt-metal main's no longer does (main's
// own llk_lib/hal/replay.h includes it next to ckernel.h). Each tree's lltt.h matches its own sfpi compiler.
#include "lltt.h"
namespace amm {
using namespace ckernel;
// The within-tile walk of a 32x32 x 32x32 (no transpose) matmul: ADDR_MOD_0, 1, 2, 4 exactly as the LLK's
// matmul_configure_addrmod sets them (same values in aa12bcf, 27250736 and main 21a3626). Written out here because
// the LLK's signature changed (main 2026-11: a third template parameter ROW_MOP and ct / rt arguments) and the row
// MOP below sets ADDR_MOD_3, 5, 6 itself.
// PK (DESIGN.md 2.102), AMM_IN0_PK == 4: the in0 tile is four 8-row pages stacked (mm2d_in0_sender.cpp AMM_IN0_PK), unpacked
// as one 32x32 tile: page a's two 8x16 faces sit at SrcB rows 16 a (K 0-15) and 16 a + 8 (K 16-31), where a 32x32 tile
// has rows 8a.. of K face j at 32 (a / 2) + 16 j + 8 (a % 2). The walk below reads SrcB 0, 8, 0, 8, 32, 40, 32, 40, 16,
// 24, .. (the carriage return wraps at the register's 64 rows: ADDR_MOD_4's 32 + 48 = 80 is row 16); with ADDR_MOD_0's
// SrcB step 16 and ADDR_MOD_4's 40 it reads 0, 16, 0, 16, 32, 48, 32, 48, 8, 24, 8, 24, 40, 56, 40, 56: the same 8-row
// chunks in the same order. SrcA and Dst are unchanged (the output is a plain 32x32 tile of the four pages' rows).
// AMM_IN0_PK == 2 (two 16-row pages) is the 32x32 face layout already: no change.
inline void tile_walk_addrmod() {
    constexpr uint32_t B0 = AMM_IN0_PK == 4 ? 16 : 8, B4 = AMM_IN0_PK == 4 ? 40 : 48;
    addr_mod_t{.srca = {.incr = 0, .clr = 0, .cr = 0}, .srcb = {.incr = B0, .clr = 0, .cr = 0}, .dest = {.incr = 8, .clr = 0, .cr = 0}}
        .set(ADDR_MOD_0);
    addr_mod_t{.srca = {.incr = 16, .clr = 0, .cr = 0}, .srcb = {.incr = 0, .clr = 0, .cr = 1}, .dest = {.incr = 8, .clr = 0, .cr = 0}}
        .set(ADDR_MOD_1);
    addr_mod_t{.srca = {.incr = 0, .clr = 0, .cr = 1}, .srcb = {.incr = 32, .clr = 0, .cr = 1}, .dest = {.incr = 8, .clr = 0, .cr = 0}}
        .set(ADDR_MOD_2);
    addr_mod_t{.srca = {.incr = 32, .clr = 0, .cr = 1}, .srcb = {.incr = B4, .clr = 0, .cr = 1}, .dest = {.incr = 0, .clr = 0, .cr = 1}}
        .set(ADDR_MOD_4);
}
// Row MOP: one MOP run multiplies one in0 tile (SrcB, reused) by CT in1 tiles (SrcA, one per tile), all fidelity
// phases, walking Dst by address modifiers (no per-tile Dst offset write). The stock MOP covers one tile per run and
// the LLK rewrites the Dst offset (SETC16) before each run.
// K_INNER: the last tile of a run returns Dst to the row base (ADDR_MOD_3), so consecutive runs accumulate over K
// into the same ct tiles; else Dst moves on to the next tile (ADDR_MOD_6), so consecutive runs fill rows.
template <MathFidelity F, bool K_INNER = false>
inline void row_mop_init(const uint32_t ct) {
    constexpr bool hf = is_high_fidelity(F);
    tile_walk_addrmod();  // ADDR_MOD_0,1,2,4 as stock (within-tile walk)
    // phase end: SrcA/SrcB back to 0, Dst back to the tile base (CR), next fidelity phase
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(ADDR_MOD_5);
    // tile end: SrcA/SrcB back to 0, Dst to the next tile (CR + 64), fidelity phase 0
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_6);
    // row end, K inner: SrcA/SrcB/Dst back to 0 (Dst offset = row base), fidelity phase 0
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3);
    load_replay_buf(ckernel::math::replay_buf_offset, 15, [] {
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
    });
    constexpr uint32_t phases = hf ? to_underlying(F) : 1;
    ckernel_template tmp(
        ct, phases, lltt::replay_insn(ckernel::math::replay_buf_offset, 15), TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_6, 0));
    tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, K_INNER ? ADDR_MOD_3 : ADDR_MOD_6, 0));
    tmp.program();
    math::reset_counters(p_setrwc::SET_ABD_F);
}
// Re-program only the row MOP's tile count (the address modifiers and the replay buffer stay as row_mop_init left
// them): the 2D remainder subblock (AMM_REM_W, mm2d_compute.cpp) switches between the full width and the remainder
// width twice per subblock row. ckernel_template::program waits for the MOP to drain (mop_sync) before rewriting it.
template <MathFidelity F, bool K_INNER = false>
inline void row_mop_set_ct(const uint32_t ct) {
    constexpr bool hf = is_high_fidelity(F);
    constexpr uint32_t phases = hf ? to_underlying(F) : 1;
    ckernel_template tmp(
        ct, phases, lltt::replay_insn(ckernel::math::replay_buf_offset, 15), TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_6, 0));
    tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, K_INNER ? ADDR_MOD_3 : ADDR_MOD_6, 0));
    tmp.program();
}
// one row (Dst tiles dst .. dst + ct - 1) over nk K steps (MOP built with K_INNER)
inline void row_k_block(const uint32_t dst, const uint32_t nk) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (uint32_t k = 0; k < nk; ++k) {
        ckernel_template::run();
    }
}
}  // namespace amm
#endif
#ifdef TRISC_UNPACK
namespace amm {
using namespace ckernel;
using namespace ckernel::unpacker;
template <uint32_t CTX>
inline void unpack_row_ctx(const uint32_t ct, const uint32_t nk) {
    constexpr uint32_t A_BASE = CTX ? THCON_SEC0_REG3_Base_cntx1_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32;
    constexpr uint32_t B_BASE = CTX ? THCON_SEC1_REG3_Base_cntx1_address_ADDR32 : THCON_SEC1_REG3_Base_address_ADDR32;
    for (uint32_t k = 0; k < nk; ++k) {
        TTI_UNPACR(SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 2, B_BASE);
        TTI_NOP;
        for (uint32_t c = 0; c + 1 < ct; ++c) {
            TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 0, A_BASE);
            TTI_NOP;
        }
        TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 1, A_BASE);
        TTI_NOP;
    }
}
// One output row over nk K steps: in0 tiles i0 .. i0 + nk - 1 (contiguous along K) to SrcB, and per K step ct in1
// tiles (row k of the in1 block, a_stride tiles per row, starting at i1) to SrcA. Addresses advance with
// CFGSHIFTMASK (one instruction, no stall) instead of the LLK's read / add / stall-on-unpacker / write per tile.
// The start addresses go into the idle one of the two unpacker config contexts (the LLK's protocol: at most one
// call in flight while the next is configured), never into the context queued unpacks may still read.
inline void unpack_row(
    const uint32_t cb0, const uint32_t cb1, const uint32_t i0, const uint32_t i1, const uint32_t ct, const uint32_t nk,
    const uint32_t a_stride) {
    const uint32_t ia = get_operand_id(cb1), ib = get_operand_id(cb0);
    const uint32_t ta = get_local_cb_interface(ia).fifo_page_size, tb = get_local_cb_interface(ib).fifo_page_size;
    volatile uint32_t* cfg = get_cfg_pointer();
    // The address steps live in SCRATCH_SEC0..2, which (unlike the base addresses) have no per-context copy: a queued
    // call of the other context reads them in its CFGSHIFTMASKs until it ends. When a step changes (the 2D remainder
    // subblock's row width, AMM_REM_W; a fused MLP's phase change), wait until no call is in flight before rewriting
    // them. F3, 2026-11-24: without this the subblock before the remainder and the remainder itself took the other
    // width's row jump for their last K steps (exabox 233420: those two subblocks 29-61 % wrong, the rest exact).
    const uint32_t s1 = ta * (a_stride - ct + 1);
    static uint32_t sc0 = 0, sc1 = 0, sc2 = 0;
    const bool same = sc0 == ta && sc1 == s1 && sc2 == tb;
    wait_for_next_context(same ? 2 : 1);
    sc0 = ta;
    sc1 = s1;
    sc2 = tb;
    const uint32_t a0 = get_local_cb_interface(ia).fifo_rd_ptr - 1 + ta * i1;
    const uint32_t b0 = get_local_cb_interface(ib).fifo_rd_ptr - 1 + tb * i0;
    if (unp_cfg_context == 0) {
        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = a0;
        cfg[THCON_SEC1_REG3_Base_address_ADDR32] = b0;
    } else {
        cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = a0;
        cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = b0;
    }
    cfg[SCRATCH_SEC0_val_ADDR32] = ta;
    cfg[SCRATCH_SEC1_val_ADDR32] = s1;
    cfg[SCRATCH_SEC2_val_ADDR32] = tb;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    if (unp_cfg_context == 0) {
        unpack_row_ctx<0>(ct, nk);
    } else {
        unpack_row_ctx<1>(ct, nk);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
}  // namespace amm
#endif
