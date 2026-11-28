// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Key LayerNorm statistics and normalization on the SFPU, in place on one tile-row (4 fp32 tiles, D = 128) held in
// DEST tiles 0..3: x <- (x - mean) * rsqrt(var + eps), all in fp32.
//
// Raw SFPU (bypasses ckl::reduce + ckl::sub / square / mul): a row's 128 values are the 16 SFPU vectors (4 tiles x
// 2 faces x even / odd columns) of its 4-row group; each lane of a vector is (row, column % 8), so a row reduce is
// 15 lane-wise adds plus a cyclic 8-lane butterfly (SFPSHFT2 rotates), which leaves the row sum in every lane of the
// row. Mean and rstd are then already broadcast for the lane-wise normalize: no reduce tile, no broadcast unpack, no
// intermediate CB.
#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_ops.h"

namespace ckernel::sfpu {

sfpi_inline sfpi::vFloat key_ln_hsum(sfpi::vFloat v) {
    sfpi::vFloat t = sfpi::subvec_shflror1(v);
    v = v + t;
    t = sfpi::subvec_shflror1(v);
    t = sfpi::subvec_shflror1(t);
    v = v + t;
    t = sfpi::subvec_shflror1(v);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    return v + t;
}

template <int NR>
sfpi_inline sfpi::vFloat key_ln_rsqrt(sfpi::vFloat v) {
    sfpi::vUInt magic = sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::sFloat16b(0x5f37)));
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(magic - (sfpi::as<sfpi::vUInt>(v) >> 1));
    sfpi::vFloat nh = v * -0.5f;
#pragma GCC unroll 4
    for (int i = 0; i < NR; ++i) {
        y = ((y * y) * nh + 1.5f) * y;
    }
    return y;
}

// dst_reg offset (relative to the 4-row group's base) of vector k of the group: tile k / 4, face (k / 2) % 2 of the
// face pair, column parity k % 2.
constexpr int key_ln_off(int k) { return (k >> 2) * 32 + ((k >> 1) & 1) * 8 + (k & 1); }

// Statistics of the 4-row group at dst_reg offset B: x -> x * r + b normalizes it.
//   MODE 0: two passes, the centered values stored back to DEST in the variance pass (b = 0 on the stored values).
//   MODE 1: one pass, var = E[x^2] - mean^2.
//   MODE 2: two passes, the variance pass reads x again without storing; x * r - mean * r in the normalize pass.
//   MODE 3 / 4: MODE 1 / 2 statistics, SFPLOADMACRO normalize (key_ln_apply_macro).
template <int MODE, int NR, std::uint32_t EPS_BITS, int B>
sfpi_inline void key_ln_stats(sfpi::vFloat& r, sfpi::vFloat& b) {
    constexpr float eps = __builtin_bit_cast(float, EPS_BITS);
    constexpr float inv_n = 1.0f / 128.0f;
    if constexpr (MODE == 1) {
        sfpi::vFloat x = sfpi::dst_reg[B + key_ln_off(0)];
        sfpi::vFloat s = x;
        sfpi::vFloat q = x * x;
#pragma GCC unroll 16
        for (int k = 1; k < 16; ++k) {
            x = sfpi::dst_reg[B + key_ln_off(k)];
            s += x;
            q = x * x + q;
        }
        sfpi::vFloat m = key_ln_hsum(s) * inv_n;
        r = key_ln_rsqrt<NR>(key_ln_hsum(q) * inv_n - m * m + eps);
        b = -m * r;
    } else {
        sfpi::vFloat s0 = sfpi::dst_reg[B + key_ln_off(0)];
        sfpi::vFloat s1 = sfpi::dst_reg[B + key_ln_off(1)];
#pragma GCC unroll 16
        for (int k = 2; k < 16; k += 2) {
            s0 += sfpi::dst_reg[B + key_ln_off(k)];
            s1 += sfpi::dst_reg[B + key_ln_off(k + 1)];
        }
        sfpi::vFloat m = key_ln_hsum(s0 + s1) * inv_n;
        sfpi::vFloat q0 = 0.0f, q1 = 0.0f;
#pragma GCC unroll 16
        for (int k = 0; k < 16; k += 2) {
            sfpi::vFloat c0 = sfpi::dst_reg[B + key_ln_off(k)] - m;
            sfpi::vFloat c1 = sfpi::dst_reg[B + key_ln_off(k + 1)] - m;
            if constexpr (MODE == 0) {
                sfpi::dst_reg[B + key_ln_off(k)] = c0;
                sfpi::dst_reg[B + key_ln_off(k + 1)] = c1;
            }
            q0 = c0 * c0 + q0;
            q1 = c1 * c1 + q1;
        }
        r = key_ln_rsqrt<NR>(key_ln_hsum(q0 + q1) * inv_n + eps);
        b = MODE == 0 ? sfpi::vFloat(0.0f) : -m * r;
    }
}

template <int MODE, int B>
sfpi_inline void key_ln_apply(sfpi::vFloat r, sfpi::vFloat b) {
#pragma GCC unroll 16
    for (int k = 0; k < 16; ++k) {
        if constexpr (MODE == 0) {
            sfpi::dst_reg[B + key_ln_off(k)] = sfpi::dst_reg[B + key_ln_off(k)] * r;
        } else {
            sfpi::dst_reg[B + key_ln_off(k)] = sfpi::dst_reg[B + key_ln_off(k)] * r + b;
        }
    }
}

// SFPLOADMACRO normalize: each macro-scheduled load of x issues L16 = r * x + b on the MAD unit (template 0, VB = the
// loaded register) and stores L16 back to x's address two instructions later, so the 16 vectors of a group take one
// issue slot each instead of load + MAD + store. r and b live in LREG6 / LREG7 for the group; LREG4 is the load
// target.
constexpr std::uint32_t KEY_LN_VD = 4;

inline void key_ln_macro_init() {
    TTI_SFPMAD(p_sfpu::LREG6, 0, p_sfpu::LREG7, 12, 0);
    constexpr std::uint32_t simple_bits = 0;
    constexpr std::uint32_t mad_bits = 0x80 | 0x40 | (0 << 3) | 4;
    constexpr std::uint32_t round_bits = 0;
    constexpr std::uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPCONFIG(0, 4 + 0, 0);
    TTI_SFPCONFIG(0x110, 8, 1);
}

template <int K = 0>
sfpi_inline void key_ln_apply_macro() {
    if constexpr (K < 16) {
        TTI_SFPLOADMACRO((0 << 2) | (KEY_LN_VD & 3), 0, ADDR_MOD_7, (2 * key_ln_off(K)) | (KEY_LN_VD >> 2));
        key_ln_apply_macro<K + 1>();
    } else {
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
}

// G = 4-row groups per loop iteration (1 or 2; 2 lets the compiler overlap one group's butterflies with the other's
// loads).
template <int MODE, int G, int NR, std::uint32_t EPS_BITS>
inline void calculate_key_ln() {
    if constexpr (MODE >= 3) {
        key_ln_macro_init();
    }
#pragma GCC unroll 0
    for (int h = 0; h < 2; ++h) {
#pragma GCC unroll 0
        for (int q = 0; q < 4; q += G) {
            if constexpr (MODE >= 3) {
                sfpi::vFloat r, b;
                key_ln_stats<MODE - 2, NR, EPS_BITS, 0>(r, b);
                sfpi::l_reg[sfpi::LRegs::LReg6] = r;
                sfpi::l_reg[sfpi::LRegs::LReg7] = b;
                key_ln_apply_macro();
                sfpi::dst_reg += 2;
            } else if constexpr (G == 1) {
                sfpi::vFloat r, b;
                key_ln_stats<MODE, NR, EPS_BITS, 0>(r, b);
                key_ln_apply<MODE, 0>(r, b);
                sfpi::dst_reg += 2;
            } else {
                sfpi::vFloat r0, b0, r1, b1;
                key_ln_stats<MODE, NR, EPS_BITS, 0>(r0, b0);
                key_ln_stats<MODE, NR, EPS_BITS, 2>(r1, b1);
                key_ln_apply<MODE, 0>(r0, b0);
                key_ln_apply<MODE, 2>(r1, b1);
                sfpi::dst_reg += 2;
                sfpi::dst_reg += 2;
            }
        }
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            sfpi::dst_reg += 2;
        }
    }
}

}  // namespace ckernel::sfpu
#endif
