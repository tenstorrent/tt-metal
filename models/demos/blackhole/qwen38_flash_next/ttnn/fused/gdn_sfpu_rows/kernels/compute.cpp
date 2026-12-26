// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The GDN recurrence of one (value head, 32-column state block) item over R rows on the SFPU, the state held in DST
// for all rows. State layout (gdn_sfpu_rows.to_sfpu_layout): the slice's 128 key rows are the 128 SFPU vectors of DST
// tiles 0..3 (vector i = DST rows 4(i/2)..4(i/2)+3, even columns for even i, odd for odd i; lane (rho, e) = column
// 8 rho + e), so each lane runs one state column's chain over the key rows with the row's key / query as scalars:
//   S' = S * decay; v_read = sum_i k_i S'_i; d = (v - v_read) * beta; S = S' + k_i d; o = (sum_i q_i S_i) * 128^-0.5.
// DST tile 4 holds the v rows (vector 128 + r = row r, the same lane order), tile 5 receives the o rows.
// Variants (compile-time arg 1): 0 SFPI (scalars through per-element conversions); 1 raw SFPU instructions, the
// loop bodies replayed from the replay buffer and the row's key / query broadcasts pushed as ready SFPLOADI words
// (built by the unpack thread into cb_kq while the math thread runs the previous row); 2 as 1 with the decay kept
// as a running scalar c (S = c S_stored: the first loop only reads, v_read = c sum k_i S_i, the update adds
// (d / c) k_i, o = c sum q_i S_i; one rescaling pass after the last row); 3 as 2 with the read-only first loop as an
// SFPLOADMACRO chain (per element one SFPLOADI key + one SFPLOADMACRO whose scheduled MAD accumulates into the
// alternating load register: L0 = k S_2g + L1, L1 = k' S_2g+1 + L0; no macro stores, so no DEST write bypasses
// arbitration); 4 as 3 with the update loop as SFPLOADMACROs too (macro: load S, MAD S += (d / c) k, store 2 cycles
// later; the o MADs are regular instructions placed off the scheduled MAD cycles). The macro stores bypass DEST
// arbitration, so nothing else may write DEST meanwhile: the unpacks finished before the first loop, the packer starts
// after the commit and this kernel issues no FPU work. Compile-time arg 2: repeat (timing only: each row's SFPU work
// runs `repeat` times).
// Compile-time args: 0 rows (R), 1 variant, 2 repeat. Runtime args: 0 value head (the gate column).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

using namespace ckernel;

namespace {
constexpr uint32_t cb_state = 0, cb_vp = 1, cb_k = 2, cb_q = 3, cb_gates = 4, cb_kq = 6, cb_state_out = 16;
constexpr uint32_t cb_op = 17;
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t variant = get_compile_time_arg_val(1);
constexpr uint32_t repeat = get_compile_time_arg_val(2);
constexpr uint32_t kq_row_bytes = 1024;  // 128 key + 128 query SFPLOADI words
constexpr uint32_t state_tiles = 4, v_tile = 4, o_tile = 5;
constexpr uint32_t qk_scale_bits = 0x3DB504F3;  // 128^-0.5
static_assert(rows >= 1 && rows <= 32, "rows of one tile");
static_assert(variant <= 4 && repeat >= 1, "variant 0..4");

// Element (row, col) of a 32x32 tile in face order.
constexpr uint32_t row_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}
}  // namespace

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// Row `row`'s 128 bf16 values of four bf16 tiles at `base` ([32 x 128]) as 64 words (value 2m in the low half of
// word m, 2m + 1 in the high half): eight runs of 16 contiguous elements.
inline void gdn_row_words(uint32_t base, uint32_t row, uint32_t* words) {
    const uint32_t face_row = (row >> 4) * 2, line = (row & 15) * 32;
    for (uint32_t t = 0; t < 4; ++t) {
        for (uint32_t half = 0; half < 2; ++half) {
            const volatile uint32_t* run =
                reinterpret_cast<const volatile uint32_t*>(base + t * 2048 + (face_row + half) * 512 + line);
            for (uint32_t w = 0; w < 8; ++w) {
                words[t * 16 + half * 8 + w] = run[w];
            }
        }
    }
}

sfpi_inline sfpi::vFloat gdn_bf16(uint32_t bits16) { return Converter::as_float(bits16 << 16); }

// One row of the recurrence; DST's address counter is at state row 0 on entry and on exit.
inline void gdn_sfpu_row(
    const uint32_t* keys, const uint32_t* queries, uint32_t row, uint32_t beta_bits, uint32_t decay_bits) {
    const sfpi::vFloat decay = Converter::as_float(decay_bits);
    sfpi::vFloat acc = 0.0f;
#pragma GCC unroll 0
    for (uint32_t m = 0; m < 64; ++m) {
        const uint32_t w = keys[m];
        sfpi::vFloat s = sfpi::dst_reg[0] * decay;
        acc = s * gdn_bf16(w & 0xFFFF) + acc;
        sfpi::dst_reg[0] = s;
        sfpi::dst_reg++;
        s = sfpi::dst_reg[0] * decay;
        acc = s * gdn_bf16(w >> 16) + acc;
        sfpi::dst_reg[0] = s;
        sfpi::dst_reg++;
    }
    // at vector 128: v row 0 (DST tile 4)
    for (uint32_t j = 0; j < row; ++j) {
        sfpi::dst_reg++;
    }
    const sfpi::vFloat beta = Converter::as_float(beta_bits);
    const sfpi::vFloat d = (sfpi::dst_reg[0] - acc) * beta;
    math::clear_dst_reg_addr();

    sfpi::vFloat o = 0.0f;
#pragma GCC unroll 0
    for (uint32_t m = 0; m < 64; ++m) {
        const uint32_t w = keys[m], wq = queries[m];
        sfpi::vFloat s = d * gdn_bf16(w & 0xFFFF) + sfpi::dst_reg[0];
        sfpi::dst_reg[0] = s;
        o = s * gdn_bf16(wq & 0xFFFF) + o;
        sfpi::dst_reg++;
        s = d * gdn_bf16(w >> 16) + sfpi::dst_reg[0];
        sfpi::dst_reg[0] = s;
        o = s * gdn_bf16(wq >> 16) + o;
        sfpi::dst_reg++;
    }
    // at vector 128; o row `row` is vector 160 + row (DST tile 5)
    for (uint32_t j = 0; j < 32 + row; ++j) {
        sfpi::dst_reg++;
    }
    sfpi::dst_reg[0] = o * Converter::as_float(qk_scale_bits);
    math::clear_dst_reg_addr();
}

inline void gdn_sfpu_rows_call(
    uint32_t k_addr, uint32_t q_addr, uint32_t row, uint32_t beta_bits, uint32_t decay_bits) {
    uint32_t keys[64], queries[64];
    gdn_row_words(k_addr, row, keys);
    gdn_row_words(q_addr, row, queries);
    _llk_math_eltwise_sfpu_start_(0);
    math::clear_dst_reg_addr();
    gdn_sfpu_row(keys, queries, row, beta_bits, decay_bits);
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace ckernel::sfpu
#endif

#ifdef TRISC_UNPACK
// Row `row`'s keys and queries as SFPLOADI words (bf16 immediates): key i to LReg 2 (even i) / 7 (odd i), query i to
// LReg 3 / 5; words [0, 128) keys, [128, 256) queries.
inline void gdn_build_words(uint32_t k_base, uint32_t q_base, uint32_t out, uint32_t row) {
    volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(out);
    const uint32_t face_row = (row >> 4) * 2, line = (row & 15) * 32;
    for (uint32_t t = 0; t < 4; ++t) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t offset = t * 2048 + (face_row + half) * 512 + line;
            const uint32_t* kr = reinterpret_cast<const uint32_t*>(k_base + offset);
            const uint32_t* qr = reinterpret_cast<const uint32_t*>(q_base + offset);
            // the run's 16 loads first (L1 loads take >= 8 cycles; issued back to back they overlap)
            uint32_t kv[8], qv[8];
#pragma GCC unroll 8
            for (uint32_t x = 0; x < 8; ++x) {
                kv[x] = kr[x];
                qv[x] = qr[x];
            }
            const uint32_t i0 = t * 32 + half * 16;
#pragma GCC unroll 8
            for (uint32_t x = 0; x < 8; ++x) {
                w[i0 + 2 * x] = TT_OP_SFPLOADI(2, 0, kv[x] & 0xFFFF);
                w[i0 + 2 * x + 1] = TT_OP_SFPLOADI(7, 0, kv[x] >> 16);
            }
#pragma GCC unroll 8
            for (uint32_t x = 0; x < 8; ++x) {
                w[128 + i0 + 2 * x] = TT_OP_SFPLOADI(3, 0, qv[x] & 0xFFFF);
                w[128 + i0 + 2 * x + 1] = TT_OP_SFPLOADI(5, 0, qv[x] >> 16);
            }
        }
    }
    asm volatile("fence" ::: "memory");
}
#endif

#ifdef TRISC_MATH
namespace gdn_raw {
// LRegs: 0 / 1 state rows 2g / 2g + 1, 2 / 7 their keys, 3 decay (variant 1) or c / query 2g, 5 query 2g + 1 (or
// the second predict accumulator), 4 accumulator, 6 d.
constexpr uint32_t L0 = 0, L1 = 1, L2 = 2, L3 = 3, L4 = 4, L5 = 5, L6 = 6, L7 = 7, ZERO = 9, ONE = 10;
constexpr uint32_t FP32 = 3, FLOATB = 0, LOWER = 10, NEGATE_VA = 1;
constexpr uint32_t AM0 = ADDR_MOD_7, AM_PAIR = ADDR_MOD_6;                     // +0 / +4 DST rows (one pair of vectors)
constexpr uint32_t v_addr = 256, o_addr = 320, c_addr = 384, cinv_addr = 386;  // DST tiles 4, 5, 6
constexpr uint32_t rp_predict = 0, rp_update = 8, rp_predict_lazy = 16, rp_scale = 20, rp_count = 26;

inline void load32(uint32_t lreg, uint32_t bits) {
    TT_SFPLOADI(lreg, FLOATB, bits >> 16);
    TT_SFPLOADI(lreg, LOWER, bits & 0xFFFF);
}

inline void setup() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_6);
    load_replay_buf<NoExec>(0, rp_count, [] {
        // predict, decay applied and stored (8): S *= decay; acc_a += S_2g k_2g; acc_b += S_2g+1 k_2g+1
        TTI_SFPLOAD(L0, FP32, AM0, 0);
        TTI_SFPLOAD(L1, FP32, AM0, 2);
        TTI_SFPMUL(L0, L3, ZERO, L0, 0);
        TTI_SFPMUL(L1, L3, ZERO, L1, 0);
        TTI_SFPMAD(L0, L2, L4, L4, 0);
        TTI_SFPMAD(L1, L7, L5, L5, 0);
        TTI_SFPSTORE(L0, FP32, AM0, 0);
        TTI_SFPSTORE(L1, FP32, AM_PAIR, 2);
        // update (8): S += d k; o += S q
        TTI_SFPLOAD(L0, FP32, AM0, 0);
        TTI_SFPLOAD(L1, FP32, AM0, 2);
        TTI_SFPMAD(L6, L2, L0, L0, 0);
        TTI_SFPMAD(L6, L7, L1, L1, 0);
        TTI_SFPMAD(L0, L3, L4, L4, 0);
        TTI_SFPMAD(L1, L5, L4, L4, 0);
        TTI_SFPSTORE(L0, FP32, AM0, 0);
        TTI_SFPSTORE(L1, FP32, AM_PAIR, 2);
        // predict, read only (4)
        TTI_SFPLOAD(L0, FP32, AM0, 0);
        TTI_SFPLOAD(L1, FP32, AM_PAIR, 2);
        TTI_SFPMAD(L0, L2, L4, L4, 0);
        TTI_SFPMAD(L1, L7, L5, L5, 0);
        // rescale by c in L3 (6)
        TTI_SFPLOAD(L0, FP32, AM0, 0);
        TTI_SFPLOAD(L1, FP32, AM0, 2);
        TTI_SFPMUL(L0, L3, ZERO, L0, 0);
        TTI_SFPMUL(L1, L3, ZERO, L1, 0);
        TTI_SFPSTORE(L0, FP32, AM0, 0);
        TTI_SFPSTORE(L1, FP32, AM_PAIR, 2);
    });
}

inline void update_macro(const uint32_t* words);

// The update loop and the o row (o = scale_c * acc, stored at o row `row`); d (or d / c) in L6, DST counter at 0.
inline void update_and_store(const uint32_t* words, uint32_t row, uint32_t c_bits_addr_valid) {
    TTI_SFPLOADI(L4, FLOATB, 0);
    if constexpr (variant == 4) {
        update_macro(words);
    } else {
        // the next pair's words load while this pair's instructions are pushed (words[256..] is the next page)
        uint32_t k0 = words[0], k1 = words[1], q0 = words[128], q1 = words[129];
#pragma GCC unroll 2
        for (uint32_t m = 1; m <= 64; ++m) {
            const uint32_t nk0 = words[2 * m], nk1 = words[2 * m + 1];
            const uint32_t nq0 = words[128 + 2 * m], nq1 = words[128 + 2 * m + 1];
            TT_INSN(k0);
            TT_INSN(k1);
            TT_INSN(q0);
            TT_INSN(q1);
            TTI_REPLAY(rp_update, 8, 0, 0);
            k0 = nk0;
            k1 = nk1;
            q0 = nq0;
            q1 = nq1;
        }
    }
    if (c_bits_addr_valid) {
        TTI_SFPLOAD(L7, FP32, AM0, c_addr);
        TTI_SFPMUL(L4, L7, ZERO, L4, 0);
    }
    load32(L7, qk_scale_bits);
    TTI_SFPMUL(L4, L7, ZERO, L4, 0);
    math::clear_dst_reg_addr();
    TT_SFPSTORE(L4, FP32, AM0, o_addr + 2 * row);
}

inline void row_exact(const uint32_t* words, uint32_t row, uint32_t beta_bits, uint32_t decay_bits) {
    math::clear_dst_reg_addr();
    load32(L3, decay_bits);
    TTI_SFPLOADI(L4, FLOATB, 0);
    TTI_SFPLOADI(L5, FLOATB, 0);
    uint32_t k0 = words[0], k1 = words[1];
#pragma GCC unroll 2
    for (uint32_t m = 1; m <= 64; ++m) {
        const uint32_t nk0 = words[2 * m], nk1 = words[2 * m + 1];
        TT_INSN(k0);
        TT_INSN(k1);
        TTI_REPLAY(rp_predict, 8, 0, 0);
        k0 = nk0;
        k1 = nk1;
    }
    TTI_SFPMAD(L4, ONE, L5, L4, 0);
    math::clear_dst_reg_addr();
    TT_SFPLOAD(L6, FP32, AM0, v_addr + 2 * row);
    TTI_SFPMAD(L4, ONE, L6, L6, NEGATE_VA);  // v - v_read
    load32(L7, beta_bits);
    TTI_SFPMUL(L6, L7, ZERO, L6, 0);
    update_and_store(words, row, 0);
}

// SFPLOADMACRO setup for variant 3: templates 0 / 1 = SFPMAD(VA = key LReg 2 / 7, VB = the loaded LReg, VC = the
// other load LReg); macro 0 / 1 schedule that MAD with delay 0 (sequence byte 1 = 0x80 use-loaded-as-VB | select 4 /
// 5).
inline void macro_setup() {
    TTI_SFPMAD(L2, ZERO, L1, 12, 0);  // backdoor write of template 0
    TTI_SFPMAD(L7, ZERO, L0, 13, 0);  // template 1
    TTI_SFPNOP;
    TTI_SFPLOADI(L0, LOWER, 0x8400);
    TTI_SFPLOADI(L0, 8, 0x0000);
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPLOADI(L0, LOWER, 0x8500);
    TTI_SFPLOADI(L0, 8, 0x0000);
    TTI_SFPCONFIG(0, 5, 0);
    if constexpr (variant == 4) {
        // templates 2 / 3 = SFPMAD(VA = d LReg 6, VB = key LReg 2 / 7, VC = the loaded LReg); macro 2 / 3: that MAD
        // at delay 0 (byte 1 = select 6 / 7, loaded value as VC) and the store of the loaded LReg at delay 2 (byte 3)
        TTI_SFPMAD(L6, L2, ZERO, 14, 0);
        TTI_SFPMAD(L6, L7, ZERO, 15, 0);
        TTI_SFPNOP;
        TTI_SFPLOADI(L0, LOWER, 0x0600);
        TTI_SFPLOADI(L0, 8, 0x1300);
        TTI_SFPCONFIG(0, 6, 0);
        TTI_SFPLOADI(L0, LOWER, 0x0700);
        TTI_SFPLOADI(L0, 8, 0x1300);
        TTI_SFPCONFIG(0, 7, 0);
    }
    // Misc: delays count cycles; macros 2 and 3 store with their load's Mod0 (FP32)
    TTI_SFPCONFIG(variant == 4 ? 0x00C0 : 0, 8, 1);
    TTI_SFPNOP;
}

// Variant 4's update loop: per pair of state rows two macros (load, MAD S += d k, store) and two regular o MADs.
inline void update_macro(const uint32_t* words) {
    uint32_t k0 = words[0], k1 = words[1], q0 = words[128], q1 = words[129];
#pragma GCC unroll 2
    for (uint32_t m = 1; m <= 64; ++m) {
        const uint32_t nk0 = words[2 * m], nk1 = words[2 * m + 1];
        const uint32_t nq0 = words[128 + 2 * m], nq1 = words[128 + 2 * m + 1];
        TT_INSN(k0);
        TTI_SFPLOADMACRO((2 << 2) + 0, FP32, AM0, (0 << 1) + 0);
        TT_INSN(q0);
        TT_INSN(k1);
        TTI_SFPLOADMACRO((3 << 2) + 1, FP32, AM_PAIR, (1 << 1) + 0);
        TT_INSN(q1);
        TTI_SFPMAD(L0, L3, L4, L4, 0);
        TTI_SFPMAD(L1, L5, L4, L4, 0);
        k0 = nk0;
        k1 = nk1;
        q0 = nq0;
        q1 = nq1;
    }
    TTI_SFPNOP;  // the last scheduled store lands before DEST is touched again
    TTI_SFPNOP;
}

// Variant 3's first loop: sum_i k_i S_i into L1 (both macros' MADs; the chain alternates L0 / L1), then L4 = c * sum.
inline void predict_macro(const uint32_t* words) {
    TTI_SFPLOADI(L1, FLOATB, 0);
    uint32_t k0 = words[0], k1 = words[1];
#pragma GCC unroll 4
    for (uint32_t m = 1; m <= 64; ++m) {
        const uint32_t nk0 = words[2 * m], nk1 = words[2 * m + 1];
        TT_INSN(k0);
        TTI_SFPLOADMACRO((0 << 2) + 0, FP32, AM0, (0 << 1) + 0);
        TT_INSN(k1);
        TTI_SFPLOADMACRO((1 << 2) + 1, FP32, AM_PAIR, (1 << 1) + 0);
        k0 = nk0;
        k1 = nk1;
    }
    TTI_SFPNOP;  // scheduled MADs get no automatic stall: two cycles before L1 is read
    TTI_SFPNOP;
    TTI_SFPMUL(L1, L3, ZERO, L4, 0);
}

inline void lazy_start() {
    TTI_SFPLOADI(L3, FLOATB, 0x3F80);
    TTI_SFPSTORE(L3, FP32, AM0, c_addr);
    TTI_SFPSTORE(L3, FP32, AM0, cinv_addr);
}

inline void row_lazy(const uint32_t* words, uint32_t row, uint32_t beta_bits, uint32_t decay_bits, uint32_t inv_bits) {
    math::clear_dst_reg_addr();
    TTI_SFPLOAD(L6, FP32, AM0, cinv_addr);
    load32(L7, inv_bits);
    TTI_SFPMUL(L6, L7, ZERO, L6, 0);
    TTI_SFPSTORE(L6, FP32, AM0, cinv_addr);
    TTI_SFPLOAD(L3, FP32, AM0, c_addr);
    load32(L7, decay_bits);
    TTI_SFPMUL(L3, L7, ZERO, L3, 0);
    TTI_SFPSTORE(L3, FP32, AM0, c_addr);
    if constexpr (variant >= 3) {
        predict_macro(words);
    } else {
        TTI_SFPLOADI(L4, FLOATB, 0);
        TTI_SFPLOADI(L5, FLOATB, 0);
        uint32_t k0 = words[0], k1 = words[1];
#pragma GCC unroll 2
        for (uint32_t m = 1; m <= 64; ++m) {
            const uint32_t nk0 = words[2 * m], nk1 = words[2 * m + 1];
            TT_INSN(k0);
            TT_INSN(k1);
            TTI_REPLAY(rp_predict_lazy, 4, 0, 0);
            k0 = nk0;
            k1 = nk1;
        }
        TTI_SFPMAD(L4, ONE, L5, L4, 0);
        TTI_SFPMUL(L4, L3, ZERO, L4, 0);  // v_read = c * sum
    }
    math::clear_dst_reg_addr();
    TT_SFPLOAD(L6, FP32, AM0, v_addr + 2 * row);
    TTI_SFPMAD(L4, ONE, L6, L6, NEGATE_VA);
    load32(L7, beta_bits);
    TTI_SFPMUL(L6, L7, ZERO, L6, 0);
    TTI_SFPLOAD(L7, FP32, AM0, cinv_addr);
    TTI_SFPMUL(L6, L7, ZERO, L6, 0);  // d / c
    update_and_store(words, row, 1);
}

inline void lazy_finish() {
    math::clear_dst_reg_addr();
    TTI_SFPLOAD(L3, FP32, AM0, c_addr);
#pragma GCC unroll 2
    for (uint32_t m = 0; m < 64; ++m) {
        TTI_REPLAY(rp_scale, 6, 0, 0);
    }
    math::clear_dst_reg_addr();
}
}  // namespace gdn_raw

inline void gdn_raw_call(uint32_t kq_addr, uint32_t row, uint32_t beta, uint32_t decay, uint32_t inv) {
    const uint32_t* words = reinterpret_cast<const uint32_t*>(kq_addr + row * kq_row_bytes);
    _llk_math_eltwise_sfpu_start_(0);
    gdn_raw::setup();
    if constexpr (variant >= 3) {
        gdn_raw::macro_setup();
    }
    for (uint32_t k = 0; k < repeat; ++k) {
        if constexpr (variant == 1) {
            gdn_raw::row_exact(words, row, beta, decay);
        } else {
            if (row == 0 && k == 0) {
                gdn_raw::lazy_start();
            }
            gdn_raw::row_lazy(words, row, beta, decay, inv);
        }
    }
    if constexpr (variant >= 2) {
        if (row + 1 == rows) {
            gdn_raw::lazy_finish();
        }
    }
    // the invariant the SFPU ops assume: ADDR_MOD_6 advances DEST by 2
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    _llk_math_eltwise_sfpu_done_();
}
#endif

void kernel_main() {
    const uint32_t head = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_state, cb_state_out);

    CircularBuffer(cb_state).wait_front(state_tiles);
    CircularBuffer(cb_vp).wait_front(1);
    CircularBuffer(cb_k).wait_front(4);
    CircularBuffer(cb_q).wait_front(4);
    CircularBuffer(cb_gates).wait_front(2);
    const uint32_t k_addr = get_tile_address(cb_k, 0);
    const uint32_t q_addr = get_tile_address(cb_q, 0);
    const uint32_t kq_addr = get_tile_address(cb_kq, 0);

    tile_regs_acquire();
    reconfig_data_format_srca(cb_state);
    copy_init(cb_state);
    for (uint32_t t = 0; t < state_tiles; ++t) {
        copy_tile(cb_state, t, t);
    }
    reconfig_data_format_srca(cb_vp);
    copy_init(cb_vp);
    copy_tile(cb_vp, 0, v_tile);
    binop_with_scalar_tile_init();
    for (uint32_t row = 0; row < rows; ++row) {
        if constexpr (variant != 0) {
            UNPACK((gdn_build_words(k_addr, q_addr, kq_addr + row * kq_row_bytes, row)));
        }
        // the mailbox reads below also order the math thread after the unpack thread's words for this row
        const uint32_t beta_bits = read_tile_value(cb_gates, 0, row_element(row, head));
        const uint32_t decay_bits = read_tile_value(cb_gates, 0, row_element(row, 16 + head));
        const uint32_t inv_bits = read_tile_value(cb_gates, 1, row_element(row, head));
        if constexpr (variant == 0) {
            for (uint32_t k = 0; k < repeat; ++k) {
                MATH((ckernel::sfpu::gdn_sfpu_rows_call(k_addr, q_addr, row, beta_bits, decay_bits)));
            }
        } else {
            MATH((gdn_raw_call(kq_addr, row, beta_bits, decay_bits, inv_bits)));
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_state_out).reserve_back(state_tiles);
    pack_reconfig_data_format(cb_state_out);
    for (uint32_t t = 0; t < state_tiles; ++t) {
        pack_tile(t, cb_state_out);
    }
    CircularBuffer(cb_state_out).push_back(state_tiles);
    CircularBuffer(cb_op).reserve_back(1);
    pack_reconfig_data_format(cb_op);
    pack_tile(o_tile, cb_op);
    CircularBuffer(cb_op).push_back(1);
    tile_regs_release();

    CircularBuffer(cb_state).pop_front(state_tiles);
    CircularBuffer(cb_vp).pop_front(1);
    CircularBuffer(cb_k).pop_front(4);
    CircularBuffer(cb_q).pop_front(4);
    CircularBuffer(cb_gates).pop_front(2);
}
