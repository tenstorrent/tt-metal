// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_ops.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_rand.h"  // make_lane_salt, rand_prng, begin/finish_mix_uint32_mul24

namespace ckernel {
namespace sfpu {

// probability should be between 0 - INT_MAX (signed)
// scale should be binary representation of a float32
//
// The Vector Unit PRNG is a 32-bit LFSR that shifts in a single new bit per draw, and seeding gives lane L the
// seed advanced by 97 - 2L steps (tt-isa-documentation, VectorUnit.md#prng). Raw draws are therefore bit-shifted
// copies of one another, along a lane (draw n+1 is draw n >> 1 plus one new bit) and across lanes (lane L's draw n
// is lane L+1's draw n+2), so thresholding them directly gives correlated and repeated keep/drop decisions.
// Each draw is salted per lane and passed through rand's bijective finalizer before the comparison: the same
// decorrelation rand_tile uses. The finalizer is a bijection, so the 31 compared bits stay uniform.
// One row of 32 elements: data in LREG6, scale in LREG1, threshold in LREG2, lane salt in LREG3; on entry LREG0
// holds this row's salted draw and LREG5 its first mixer stage. Stores with ADDR_MOD_6 (dest += 2).
inline void dropout_row() {
    // dst_reg[0] = dst_reg[0] * scale
    TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    TTI_SFPMUL(p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);

    // LREG4 = mix(draw + salt); also reads the next row's raw draw into LREG0.
    finish_mix_uint32_mul24();
    // Unset sign-bit for easy comparison with probability
    TTI_SFPSETSGN(0, p_sfpu::LREG4, p_sfpu::LREG4, 1);

    // v_if (rand <= probability) dst_reg[0] = 0.0f;
    TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG4, 10);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
    TTI_SFPENCC(0, 0, 0, 0);

    // Prime the next row's mixer (the read after the face's last row is discarded).
    TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_CC_NONE);
    begin_mix_uint32_mul24();

    TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_dropout(uint probability, uint scale) {
    TT_SFPLOADI(p_sfpu::LREG1, 10, scale & 0xFFFF);
    TT_SFPLOADI(p_sfpu::LREG1, 8, scale >> 16);
    TT_SFPLOADI(p_sfpu::LREG2, 10, probability & 0xFFFF);
    TT_SFPLOADI(p_sfpu::LREG2, 8, probability >> 16);

    // LREG3 = lane salt (uses LREG4/LREG5 as scratch). Prime the first row's mixer: LREG5 = f(LREG0).
    make_lane_salt();
    rand_prng<p_sfpu::LREG0>();
    TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_CC_NONE);
    begin_mix_uint32_mul24();

    // Record the row into the replay buffer while executing it, then replay it for the other rows, as rand does.
    constexpr std::uint32_t row_instruction_count = 19;
    constexpr std::uint32_t replay_start = 0;
    load_replay_buf<Exec>(replay_start, row_instruction_count, [] { dropout_row(); });
#pragma GCC unroll 7
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(replay_start, row_instruction_count, 0, 0);
    }
}

template <bool APPROXIMATION_MODE>
inline void dropout_init(const uint seed) {
    math::reset_counters(p_setrwc::SET_ABD_F);
    init_prng_seed(seed);
}

}  // namespace sfpu
}  // namespace ckernel
