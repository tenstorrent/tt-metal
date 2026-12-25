// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_rand.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

constexpr std::uint32_t SFPGT_MOD1_SET_VD = 0x8;  // write all 1s / all 0s to lreg_dest, CC untouched
// p = 1 is INT_MAX.
constexpr std::uint32_t DROPOUT_PROBABILITY_MAX = 0x7FFFFFFF;
constexpr std::uint32_t DROPOUT_ROTATE_SHIFT_L16 = 16;
// Dropout's own stream, one per compute core; zero (not ready) at the start of every kernel launch.
inline RandStream dropout_streams[RAND_COMPUTE_CORES]{};

// This compute core's dropout stream.
inline RandStream& _dropout_stream_() { return dropout_streams[_current_compute_core_()]; }

// Keeps x * scale where rand > threshold (signed), else stores +0. No CC.
template <std::uint32_t lreg_rand>
inline void _dropout_apply_pass_() {
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, 0 /* dest_reg */);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG0, 0 /* mod1 */);
    TTI_SFPGT(p_sfpgt::IMM12_INT32, p_sfpu::LREG2, lreg_rand, SFPGT_MOD1_SET_VD);  // rand = rand > thr ? ~0 : 0
    TTI_SFPAND(lreg_rand, p_sfpu::LREG0);                                          // dropped -> +0
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0 /* done */, 0 /* dest_reg */);
}

// Two passes from one hash: the first compares the hash, the second the hash rotated by 16 bits, so both
// passes compare all 32 bits. Expects LREG1 = scale, LREG2 = threshold, LREG4 = this pair's index,
// LREG6 = key, LREG7 = mixer multiplier. LREG0 and LREG5 are the mixer's scratch until the hash is done.
inline void _calculate_dropout_sfp_pass_pair_() {
    TTI_SFPSHFT(MIX_SHIFT_R16, p_sfpu::LREG4, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_SRC_C);               // x = index >> 16
    TTI_SFPXOR(p_sfpu::LREG4, p_sfpu::LREG3);                                                       // x ^= index
    TTI_SFPIADD(2 * RAND_INDEX_STRIDE, p_sfpu::LREG4, p_sfpu::LREG4, SFPIADD_MOD1_IMM_NO_CC);       // next pair's index
    _rand_mix_<p_sfpu::LREG3, p_sfpu::LREG5, p_sfpu::LREG0>();                                      // LREG3 = hash
    TTI_SFPSHFT(DROPOUT_ROTATE_SHIFT_L16, p_sfpu::LREG3, p_sfpu::LREG5, SFPSHFT_MOD1_IMM_SRC_C);  // LREG5 = hash << 16
    TTI_SFPSHFT(MIX_SHIFT_R16, p_sfpu::LREG3, p_sfpu::LREG0, SFPSHFT_MOD1_IMM_SRC_C);  // LREG0 = hash >> 16 (logical)
    TTI_SFPOR(p_sfpu::LREG0, p_sfpu::LREG5);  // LREG5 = rotl16(hash); LREG0 is free until the pass's SFPLOAD
    _dropout_apply_pass_<p_sfpu::LREG3>();
    _dropout_apply_pass_<p_sfpu::LREG5>();
}

// p = 0 body: out = x * scale, no compare.
inline void _calculate_dropout_scale_sfp_rows_() {
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, 0 /* dest_reg */);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG0, 0 /* mod1 */);
    TTI_SFPSTORE(
        p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0 /* done */, 0 /* dest_reg */);  // Dest += SFP_ROWS
}

inline void _dropout_load_u32_(const std::uint32_t lreg, const std::uint32_t value) {
    TT_SFPLOADI(lreg, sfpi::SFPLOADI_MOD0_LOWER, value & 0xFFFF /* imm16 */);
    TT_SFPLOADI(lreg, sfpi::SFPLOADI_MOD0_UPPER, value >> 16 /* imm16 */);
}

/**
 * @brief Dropout over one face of Dest; probability = p * INT_MAX, scale = fp32 bits (normally 1 / (1 - p)).
 * Each hash serves two passes: the second compares it rotated by 16 bits, at full resolution.
 * @note Requires @ref dropout_init. Inline body, no replay, so other ops' recorded replays stay valid. Clobbers
 * LREG0-LREG7.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_dropout(const std::uint32_t probability, const std::uint32_t scale) {
    LLK_ASSERT(
        probability <= DROPOUT_PROBABILITY_MAX,
        "dropout: probability is p * INT_MAX and is compared signed; bit 31 must be clear");
    // The compute API always runs dropout_kernel_init before dropout_tile. In a release build this assert compiles
    // out, and a dropout without dropout_init would draw from key 0.
    LLK_ASSERT(_dropout_stream_().ready, "dropout: call dropout_init first");
    _dropout_load_u32_(p_sfpu::LREG1, scale);
    if (probability == 0) {
        // p = 0 keeps every datum: skip the RNG setup, but keep the counter moving
        // so later faces' indices stay identical to the p > 0 stream.
        _rand_advance_counter_<ITERATIONS>(_dropout_stream_());
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            _calculate_dropout_scale_sfp_rows_();
        }
        return;
    }
    static_assert(ITERATIONS % 2 == 0, "dropout draws one hash per pair of passes");
    // Keep iff signed(rand) > threshold: the same P(drop) = (prob + 1) / 2^31 as (rand & INT_MAX) <= prob.
    _dropout_load_u32_(p_sfpu::LREG2, (2u * probability + 1u) ^ 0x80000000u);
    _rand_begin_face_<p_sfpu::LREG4, ITERATIONS>(_dropout_stream_());
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS / 2; d++) {
        _calculate_dropout_sfp_pass_pair_();
    }
}

/**
 * @brief Seed this launch's dropout stream and program ADDR_MOD_6 (Dest += SFP_ROWS on store).
 * @note Other SFPU inits that write ADDR_MOD_6 must run before this one.
 */
template <bool APPROXIMATION_MODE>
inline void dropout_init(const std::uint32_t seed) {
    _rand_stream_seed_(_dropout_stream_(), seed);
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = ckernel::math::SFP_ROWS},
    }
        .set(ADDR_MOD_6);
}

}  // namespace sfpu
}  // namespace ckernel
