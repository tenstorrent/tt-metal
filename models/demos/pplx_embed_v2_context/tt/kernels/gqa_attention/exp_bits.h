// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// exp(x * SCORE_GAIN - SHIFT) of whole bf16 DEST tiles at one SFPU instruction per 32 values.
//
// The bits of a bf16 number, read as an integer, are close to 128 * (log2(value) + 127) (N. Schraudolph, "A Fast,
// Compact Approximation of the Exponential Function"), so i = (x - SHIFT) * 128 / ln2 + 127 * 128 - C, rounded to an integer, is
// the result. It is stored as a 16-bit integer: the packer has to take DEST as UInt16 and the reader of the buffer
// as Float16_b. That needs no shift, and one SFPLOADMACRO does all of it:
//
//   t | load | mad            | round             | store
//   0 | v    |                |                   |
//   1 |      | v = v * A + B  |                   |
//   3 |      |                | L16 = int16(v)    |
//   4 |      |                |                   | L16
//
// The integer is sign + magnitude and the store drops the sign: valid for x - SHIFT in (-140, 88), where
// values below -88 come out as positive numbers under 2^-37 instead of 0. Relative error within +-3 %, like the general approximate exp.

#pragma once

constexpr float SHIFT = EXP_SHIFT;  // see gqa_attention.py

#ifdef TRISC_PACK
#include "ckernel_sfpu_exp.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

inline void exp_bits_init() {
    constexpr uint32_t a = __builtin_bit_cast(uint32_t, 184.66496523f * SCORE_GAIN);
    constexpr uint32_t b = __builtin_bit_cast(uint32_t, 16250.409f - 184.66496523f * SHIFT);
    _init_sfpu_config_reg();
    math::reset_counters(p_setrwc::SET_ABD_F);
    TTI_SFPLOADI(0, 0xA, a & 0xFFFF);
    TTI_SFPLOADI(0, 0x8, a >> 16);
    TTI_SFPCONFIG(0, 12, 0);
    TTI_SFPLOADI(0, 0xA, b & 0xFFFF);
    TTI_SFPLOADI(0, 0x8, b >> 16);
    TTI_SFPCONFIG(0, 13, 0);
    TTI_SFPMAD(12, 0, 13, 13, 0);           // instruction template 1: L12 * [v] + L13
    TTI_SFP_STOCH_RND(0, 0, 0, 0, 14, 7);  // instruction template 2: to int16, nearest
    constexpr uint32_t mad = 0x80 | (0 << 3) | 5;
    constexpr uint32_t round = 0x40 | (2 << 3) | 6;
    constexpr uint32_t store = 0x40 | (3 << 3) | 3;
    TTI_SFPLOADI(0, 0xA, mad << 8);
    TTI_SFPLOADI(0, 0x8, (store << 8) | round);
    TTI_SFPCONFIG(0, 4, 0);                                    // macro sequence 0
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::UINT16, 8, 1);  // store mode of the macros
    load_replay_buf(0, 32, [] {
#define EXP_BITS_4                                                    \
    TTI_SFPLOADMACRO(0, InstrModLoadStore::FP16B, ADDR_MOD_6, 0);    \
    TTI_SFPLOADMACRO(1, InstrModLoadStore::FP16B, ADDR_MOD_6, 0);    \
    TTI_SFPLOADMACRO(2, InstrModLoadStore::FP16B, ADDR_MOD_6, 0);    \
    TTI_SFPLOADMACRO(3, InstrModLoadStore::FP16B, ADDR_MOD_6, 0);
        EXP_BITS_4 EXP_BITS_4 EXP_BITS_4 EXP_BITS_4 EXP_BITS_4 EXP_BITS_4 EXP_BITS_4 EXP_BITS_4
#undef EXP_BITS_4
    });
}

template <uint32_t dummy>
inline void exp_bits_tiles(uint32_t tiles) {
    for (uint32_t i = 0; i < tiles; ++i) {
        TTI_REPLAY(0, 32, 0, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

}  // namespace ckernel::sfpu
#endif

#ifdef TRISC_MATH
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

// DEST tiles 0..3 divided by tile 4, times OUT_GAIN.
template <uint32_t dummy>
inline void divide_four() {
    constexpr uint32_t n = 32;  // sfpi rows of a tile
    for (uint32_t i = 0; i < n; ++i) {
        sfpi::vFloat s = sfpi::dst_reg[4 * n];
        sfpi::vFloat r = sfpi::approx_recip(s);
        r = r * (2.0f * OUT_GAIN - OUT_GAIN * s * r);
        sfpi::dst_reg[0] = sfpi::dst_reg[0] * r;
        sfpi::dst_reg[n] = sfpi::dst_reg[n] * r;
        sfpi::dst_reg[2 * n] = sfpi::dst_reg[2 * n] * r;
        sfpi::dst_reg[3 * n] = sfpi::dst_reg[3 * n] * r;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif
