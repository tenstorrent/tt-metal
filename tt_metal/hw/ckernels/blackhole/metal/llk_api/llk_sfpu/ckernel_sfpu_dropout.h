// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_ops.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// probability should be between 0 - INT_MAX (signed)
// scale should be binary representation of a float32
//
// A row draws one pseudorandom number per lane and drops the lanes whose number, without its top bit, is at most
// probability. The lanes are dropped by a mask and not under the lane flags: the comparison writes all ones or
// zero into the register of the random number, and one SFPAND with it leaves the scaled sample or +0.0. The lane
// flags are not touched, so every row draws in all lanes, in row order, exactly once.
//
// The row is recorded while its first copy executes and replayed for the other rows. The store advances Dest
// through ADDR_MOD_6 (dest += 2), which the hw configure sets.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_dropout(uint probability, uint scale) {
    // SFPU microcode

    constexpr std::uint32_t sample = p_sfpu::LREG0;
    constexpr std::uint32_t scale_reg = p_sfpu::LREG1;
    constexpr std::uint32_t threshold = p_sfpu::LREG2;
    constexpr std::uint32_t random = p_sfpu::LREG3;

    // A sample is dropped when the 32-bit difference probability - rand is not negative, rand being in
    // [0, 2^31). With probability in [0, 2^31) that is rand <= probability. A probability with its top bit set is
    // outside the documented range; the difference then wraps for rand > (probability without its top bit), so
    // exactly those samples are dropped. Either way the threshold is probability without its top bit, and only
    // the direction of the comparison differs.
    const bool difference_wraps = probability > 0x7FFFFFFFu;

    TT_SFPLOADI(scale_reg, 10, scale & 0xFFFF);
    TT_SFPLOADI(scale_reg, 8, scale >> 16);
    TT_SFPLOADI(threshold, 10, probability & 0xFFFF);
    TT_SFPLOADI(threshold, 8, (probability >> 16) & 0x7FFF);

    constexpr std::uint32_t row_len = 7;
    load_replay_buf<Exec>(0, row_len, [difference_wraps] {
        ////////////////////////
        // Scale samples
        // dst_reg[0] = dst_reg[0] * sFloat16b(scale);
        ///////////////////////
        TTI_SFPLOAD(sample, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPMUL(sample, scale_reg, p_sfpu::LCONST_0, sample, 0);

        ////////////////////////
        // Instruction SFPMOV generates a uint32_t pseudorandom number
        // when instr_mod1 = 8 and lreg_c =  9.
        // Arguments: (imm12_math, lreg_c, lreg_dest, instr_mod1)
        // Unset sign-bit for easy comparison with probability
        ////////////////////////
        TTI_SFPMOV(0, 9, random, 8);
        TTI_SFPSETSGN(0, random, random, 1);

        ////////////////////////
        // Drop samples
        // random = (sample is kept) ? all ones : 0
        // dst_reg[0] = sample & random
        // Both operands of the comparison are non-negative, so its sign-magnitude order is the integer order.
        ///////////////////////
        if (difference_wraps) {
            TTI_SFPLE(0, threshold, random, 8);  // SFPLE_MOD1_SET_VD: random = (random <= threshold) ? -1 : 0
        } else {
            TTI_SFPGT(0, threshold, random, 8);  // SFPGT_MOD1_SET_VD: random = (random > threshold) ? -1 : 0
        }
        TTI_SFPAND(sample, random, sample, 1);  // sample &= random
        TTI_SFPSTORE(sample, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    });
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(0, row_len, 0, 0);
    }
}

template <bool APPROXIMATION_MODE>
inline void dropout_init(const uint seed) {
    math::reset_counters(p_setrwc::SET_ABD_F);
    init_prng_seed(seed);
}

}  // namespace sfpu
}  // namespace ckernel
