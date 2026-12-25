// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// exp(x / 8 - SHIFT) of whole bf16 DEST tiles at one SFPU instruction per 32 values.
//
// The bits of a bf16 number, read as an integer, are close to 128 * (log2(value) + 127) (N. Schraudolph, "A Fast,
// Compact Approximation of the Exponential Function"), so i = (x / 8 - SHIFT) * 128 / ln2 + 127 * 128 - C, rounded to an integer, is
// the result. It is stored as a 16-bit integer: the packer has to take DEST as UInt16 and the reader of the buffer
// as Float16_b. That needs no shift, and one SFPLOADMACRO does all of it:
//
//   t | load | mad            | round             | store
//   0 | v    |                |                   |
//   1 |      | v = v * A + B  |                   |
//   3 |      |                | L16 = int16(v)    |
//   4 |      |                |                   | L16
//
// The integer is sign + magnitude and the store drops the sign: valid for x / 8 - SHIFT in (-140, 88), where
// values below -88 come out as positive numbers under 2^-37 instead of 0. With Clamp anything below is allowed and gives 0, at two
// instructions per 32 values (max(v, 0) at 4 between the two steps above, the round at 6, the store at 7). Relative error within +-3 %, like the general approximate exp.

#pragma once

#include <type_traits>

constexpr float SHIFT = 30.0f;  // see LOGIT_RANGE in global_attention.py

#ifdef TRISC_PACK
#include "ckernel_sfpu_exp.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

template <bool Clamp = false>
inline void exp_bits_init() {
    constexpr uint32_t a = __builtin_bit_cast(uint32_t, 23.083120654f);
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
    if constexpr (Clamp) {
        TTI_SFPSWAP(0, p_sfpu::LCONST_0, 12, 9);  // instruction template 0: max(0, [v])
    }
    // The swap (two cycles) starts beside a load; beside the multiply-add of the next values it gives wrong results.
    constexpr uint32_t clamp = Clamp ? 0x80 | (3 << 3) | 4 : 0, late = Clamp ? 3 : 0;
    constexpr uint32_t round = 0x40 | ((2 + late) << 3) | 6;
    constexpr uint32_t store = 0x40 | ((3 + late) << 3) | 3;
    TTI_SFPLOADI(0, 0xA, (mad << 8) | clamp);
    TTI_SFPLOADI(0, 0x8, (store << 8) | round);
    TTI_SFPCONFIG(0, 4, 0);                                    // macro sequence 0
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::UINT16, 8, 1);  // store mode of the macros
    if constexpr (Clamp) {
        load_replay_buf(0, 32, [] {
#define EXP_BITS_4                                                    \
    TTI_SFPLOADMACRO(0, InstrModLoadStore::FP16B, ADDR_MOD_6, 0);    \
    TTI_SFPNOP;                                                       \
    TTI_SFPLOADMACRO(1, InstrModLoadStore::FP16B, ADDR_MOD_6, 0);    \
    TTI_SFPNOP;                                                       \
    TTI_SFPLOADMACRO(2, InstrModLoadStore::FP16B, ADDR_MOD_6, 0);    \
    TTI_SFPNOP;                                                       \
    TTI_SFPLOADMACRO(3, InstrModLoadStore::FP16B, ADDR_MOD_6, 0);    \
    TTI_SFPNOP;
            EXP_BITS_4 EXP_BITS_4 EXP_BITS_4 EXP_BITS_4
#undef EXP_BITS_4
        });
        return;
    }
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

template <uint32_t Clamp>  // as in exp_bits_init()
inline void exp_bits_tiles(uint32_t tiles) {
    for (uint32_t i = 0; i < (Clamp ? 2 : 1) * tiles; ++i) {
        TTI_REPLAY(0, 32, 0, 0);
    }
    if constexpr (Clamp) {
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

}  // namespace ckernel::sfpu
#endif

// Both the pack and the math thread can run it, on different DEST tiles at the same time: exp_bits_init() on the pack
// thread sets up the shared macro and constants (once, before either thread uses them), and the threads use different
// SFPU registers. exp_bits_math_init() fills slots 0-7 of the math thread's replay buffer.
#ifdef TRISC_MATH
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

inline void exp_bits_math_init() {
    load_replay_buf(0, 8, [] {
#define EXP_BITS_4                                                \
    TTI_SFPLOADMACRO(0, InstrModLoadStore::FP16B, ADDR_MOD_6, 1); \
    TTI_SFPLOADMACRO(1, InstrModLoadStore::FP16B, ADDR_MOD_6, 1); \
    TTI_SFPLOADMACRO(2, InstrModLoadStore::FP16B, ADDR_MOD_6, 1); \
    TTI_SFPLOADMACRO(3, InstrModLoadStore::FP16B, ADDR_MOD_6, 1);
        EXP_BITS_4 EXP_BITS_4
#undef EXP_BITS_4
    });
}

template <uint32_t dummy>
inline void exp_bits_math_tiles(uint32_t tiles) {
    for (uint32_t i = 0; i < 4 * tiles; ++i) {
        TTI_REPLAY(0, 8, 0, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// DEST tiles d, d + 1 divided by d + 2, of which only the left faces are set (every column holds the row sum).
template <uint32_t dummy>
inline void divide_pair() {
    constexpr uint32_t n = 32, face = 8;  // sfpi rows of a tile and of a face
    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t i = 0; i < face; ++i) {  // a row of the left and of the right face with one reciprocal
            sfpi::vFloat s = sfpi::dst_reg[2 * n];
            sfpi::vFloat r = sfpi::approx_recip(s);
            r = r * (2.0f - s * r);
            sfpi::vFloat a = sfpi::dst_reg[0], b = sfpi::dst_reg[face], c = sfpi::dst_reg[n], d = sfpi::dst_reg[n + face];
            sfpi::dst_reg[0] = a * r;
            sfpi::dst_reg[face] = b * r;
            sfpi::dst_reg[n] = c * r;
            sfpi::dst_reg[n + face] = d * r;
            sfpi::dst_reg++;
        }
        for (uint32_t i = 0; i < face / 2; ++i) {  // over the right face; the step of one instruction is limited
            sfpi::dst_reg += 2;
        }
    }
}

}  // namespace ckernel::sfpu
#endif
