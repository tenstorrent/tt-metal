// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Pieces of the attention of a whole unit (common.hpp, joint()): its 2 to 4 rows as one tile, 8 heads to a row, so that a K, V tile is unpacked
// once and not once per row. The same sums in the same order as attend.hpp's, so the same bits: a row's products with dims 0-15 and those with
// dims 16-31 add up apart, here in DEST tiles 2 i and 2 i + 1.
//
// The scores use DEST as two banks of 4 tiles although the kernel is in full-sync mode: the exp of one bank runs on the pack thread while the FPU
// works on the other. Bank 0 has the semaphore of the usual handshake, bank 1 one that nothing else uses. The sums need all 8 tiles; they
// start when the last scores are in L1, and by then the packer has cleared both banks.
#pragma once
#include "attend.hpp"
#include "reduce.hpp"
namespace unit {
constexpr uint8_t BANK1 = ckernel::semaphore::FPU_SFPU;
#ifdef TRISC_MATH
// one in1 tile, all fidelity phases. SrcB: in0's rows in groups of 8, faces 0, 2 (dims 0-15), then 1, 3. DEST: every product adds to other rows
// than the one before. half: rows 0-15 only
template <bool transpose, bool half>
inline void mm_math_init() {
    static_assert(MATH_FIDELITY != ckernel::MathFidelity::LoFi);
    constexpr uint8_t side = transpose ? 32 : 16, dims = transpose ? 16 : 32;  // SrcA: from the left columns to the right ones, from dims 0-15 to 16-31
    addr_mod_t{.srca = {.incr = side}, .srcb = {.incr = 0}, .dest = {.incr = 16}}.set(ADDR_MOD_0);
    addr_mod_t{.srca = {.incr = 0, .clr = 0, .cr = 1}, .srcb = {.incr = 8}, .dest = {.incr = 8, .clr = 0, .cr = 1}}.set(ADDR_MOD_1);
    addr_mod_t{.srca = {.incr = 0, .clr = 0, .cr = 1}, .srcb = {.incr = 24}, .dest = {.incr = 24, .clr = 0, .cr = 1}}.set(ADDR_MOD_2);
    addr_mod_t{.srca = {.incr = dims, .clr = 0, .cr = 1}, .srcb = {.incr = 16, .clr = 0, .cr = 1},
               .dest = {.incr = static_cast<int16_t>(half ? 56 : 24), .clr = 0, .cr = 1}}.set(ADDR_MOD_3);
    addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 1, .cr = 1}, .dest = {.incr = 0, .clr = 1, .cr = 1},
               .fidelity = {.incr = 1, .clr = 0}}.set(ADDR_MOD_5);
    if constexpr (half) {
        load_replay_buf(0, 8, [] {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_3, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
        });
    } else {
        load_replay_buf(0, 16, [] {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_3, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
        });
    }
    ckernel_template t(1, to_underlying(MATH_FIDELITY), half ? TT_OP_REPLAY(0, 8, 0, 0) : TT_OP_REPLAY(0, 16, 0, 0));
    t.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F));
    t.program();
    math::reset_counters(p_setrwc::SET_ABD_F);
    math::_configure_default_zero_flag_state_();
}
// output column c of the block -> DEST tiles dst + 2 c, dst + 2 c + 1
inline void mm_math_run(const uint32_t dst, const uint32_t ct, const uint32_t steps) {
    for (uint32_t k = 0; k < steps; ++k) {
        for (uint32_t c = 0; c < ct; ++c) {
            math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst + 2 * c);
            ckernel_template::run();
        }
        TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    }
}
// SFPU vectors of row v of a unit in a tile: 4 from here on in the left faces, 4 more 8 further on
constexpr int band(int v) { return v / 2 * 16 + v % 2 * 4; }
// adds the halves of an output tile: the next tile to this one
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_fold(const int rows) {
    for (int x = 0; x < (rows > 2 ? 32 : 16); ++x) {
        sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[0]) + sfpi::vFloat(sfpi::dst_reg[32]);
        sfpi::dst_reg++;
    }
}
// then row V's sums in strips (reduce.hpp), from tiles 0, 2, 4, 6 to tile 2 V + 1
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int V>
inline void calculate_strips() {
#pragma GCC unroll 8
    for (int s = 0; s < 8; ++s) {
#pragma GCC unroll 4
        for (int w = 0; w < 4; ++w) {
            sfpi::dst_reg[32 * (2 * V + 1) + 4 * s + w] = sfpi::vFloat(sfpi::dst_reg[64 * (s / 2) + band(V) + 8 * (s % 2) + w]);
        }
    }
}
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_zero() {
    for (int x = 0; x < 32; ++x) {
        sfpi::dst_reg[0] = 0.0f;
        sfpi::dst_reg++;
    }
}
// row sums (column 0) of row v in tile 0 -> strip 0 of tile 2 v
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int V>
inline void calculate_sum_strip() {
    sfpi::dst_reg[64 * V] = sfpi::vFloat(sfpi::dst_reg[band(V)]);
    sfpi::dst_reg[64 * V + 2] = sfpi::vFloat(sfpi::dst_reg[band(V) + 2]);
}
#endif
#ifdef TRISC_PACK
// attend.hpp's exp(a + b), the same operations, with a in tile t and b in the next one
inline void exp_pack_init() {
    sfpu::_init_sfpu_config_reg();
    sfpu::_sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8, 0xaa3b);  // 1 / ln2
    sfpu::_sfpu_load_config32_(p_sfpu::LREG13, 0x42fe, 0x0000);  // 127
    sfpu::_sfpu_load_config32_(p_sfpu::LREG14, attn::EXP_C3 >> 16, attn::EXP_C3 & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, attn::EXP_C2 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, attn::EXP_C2 & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, attn::EXP_C1 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, attn::EXP_C1 & 0xFFFF);
    load_replay_buf<NoExec>(0, 28, [] { attn::exp_two<64>(); });
}
inline void exp_pack_rows(const uint32_t n) {  // 4 rows each
    for (uint32_t i = 0; i < n; ++i) {
        TTI_REPLAY(0, 28, 0, 0);
    }
}
// zeroes the columns before `from` and from `to` on, of row v
inline void calculate_drop(const int v, const int from, const int to) {
    const int at = v / 2 * 16 + v % 2 * 4;
    for (int f = 0; f < 2; ++f) {
        for (int odd = 0; odd < 2; ++odd) {
            sfpi::vInt c = sfpi::vConstTileId & 15;
            v_if(c >= to - 16 * f - odd || c < from - 16 * f - odd) {
                sfpi::dst_reg[at + 8 * f + odd] = 0.0f;
                sfpi::dst_reg[at + 8 * f + odd + 2] = 0.0f;
            }
            v_endif;
        }
    }
}
#endif
// the usual handshake (llk_math_common.h, llk_pack_common.h), a semaphore per bank
ALWI void start() { PACK((t6_semaphore_init(BANK1, 0, 1))); }
ALWI void acquire(uint32_t bank) {
    MATH(({
        if (bank) {
            TTI_SEMWAIT(p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC, semaphore::t6_sem(BANK1), p_stall::STALL_ON_MAX);
        } else {
            math_dest_wait();
        }
    }));
}
ALWI void commit(uint32_t bank) {
    MATH(({
        if (bank) {
            t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(BANK1);
        } else {
            set_math_semaphores();
        }
    }));
}
ALWI void wait(uint32_t bank) {
    PACK(({
        constexpr uint32_t what = p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_MATH | p_stall::STALL_SFPU;
        if (bank) {
            TTI_SEMWAIT(what, semaphore::t6_sem(BANK1), p_stall::STALL_ON_ZERO);
        } else {
            TTI_SEMWAIT(what, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
        }
    }));
}
ALWI void release(uint32_t bank) {
    PACK(({
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK);
        if (bank) {
            TTI_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, 1);
            t6_semaphore_get(BANK1);
        } else {
            TTI_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, 0);
            t6_semaphore_get(semaphore::MATH_PACK);
        }
    }));
}
// in0: tiles of a unit's rows, 1 x ct output tiles, 4 K tiles; the source formats are set
template <bool transpose>
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t ct, bool half) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, 1, 4)));
    MATH(({
        if (half) {
            mm_math_init<transpose, true>();
        } else {
            mm_math_init<transpose, false>();
        }
    }));
}
ALWI void mm_unpack(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t ct) { UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, 1, 4))); }
ALWI void mm_math(uint32_t dst, uint32_t ct, uint32_t steps) { MATH((mm_math_run(dst, ct, steps))); }
ALWI void exp_init() { PACK((exp_pack_init())); }
ALWI void exp(uint32_t t, bool half) { PACK((_llk_math_eltwise_unary_sfpu_params_(exp_pack_rows, t, VectorMode::None, half ? 8u : 16u))); }
ALWI void drop(uint32_t t, int v, int from, int to) { PACK((_llk_math_eltwise_unary_sfpu_params_(calculate_drop, t, VectorMode::None, v, from, to))); }
ALWI void exp_done() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)); }
ALWI void fold(int rows) {
    MATH(({
        for (uint32_t i = 0; i < 4; ++i) {
            strips::run(calculate_fold<false, DST_ACCUM_MODE>, 2 * i, rows);
        }
        strips::run(calculate_strips<false, DST_ACCUM_MODE, 0>, 0);
        strips::run(calculate_strips<false, DST_ACCUM_MODE, 1>, 0);
        if (rows > 2) {
            strips::run(calculate_strips<false, DST_ACCUM_MODE, 2>, 0);
            strips::run(calculate_strips<false, DST_ACCUM_MODE, 3>, 0);
        }
    }));
}
ALWI void zero() { MATH((strips::run(calculate_zero<false, DST_ACCUM_MODE>, 0))); }
ALWI void sum_strips(int rows) {  // row 0's are in their place
    MATH(({
        strips::run(calculate_sum_strip<false, DST_ACCUM_MODE, 1>, 0);
        if (rows > 2) {
            strips::run(calculate_sum_strip<false, DST_ACCUM_MODE, 2>, 0);
            strips::run(calculate_sum_strip<false, DST_ACCUM_MODE, 3>, 0);
        }
    }));
}
}  // namespace unit
