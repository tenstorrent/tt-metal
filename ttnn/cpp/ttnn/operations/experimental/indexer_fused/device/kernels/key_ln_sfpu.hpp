// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Key LayerNorm statistics and normalization on the SFPU, in place on one tile-row (4 fp32 tiles, D = 128) held in
// DEST tiles 0..3: x <- (x - mean) * rsqrt(var + eps), in fp32.
//
// Raw SFPU (instead of ckl::reduce + ckl::sub / square / mul through CBs): a row's 128 values
// are the 16 SFPU vectors (4 tiles x 2 faces x even / odd columns) of its 4-row group, and each lane of a vector is
// (row, column % 8), so a row sum is 15 lane-wise adds plus a cyclic 8-lane butterfly (SFPSHFT2 rotates) that leaves
// the sum in every lane of the row: mean and rstd come out already broadcast for the lane-wise normalize. The
// variance is the second pass over the centered values (exact for any mean / sd). The normalize is SFPLOADMACRO
// scheduled: one issue slot per vector instead of load + MAD + store.
#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "indexer_fused_args.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_ops.h"

namespace ckernel::sfpu {

// A row's 4 tiles as SFPU vectors: per 4-row group, kKeyLnVecsPerTile vectors per tile (2 faces x even / odd
// columns); a face holds kKeyLnRowGroups 4-row groups; a tile is two face halves (rows 0..15, 16..31).
static_assert(::indexer_fused::kTileRowTiles == 4, "key_ln_off addresses a 4-tile row");
constexpr int kKeyLnVecsPerTile = 4;
constexpr int kKeyLnRowVecs = ::indexer_fused::kTileRowTiles * kKeyLnVecsPerTile;
constexpr int kKeyLnRowGroups = 4;
constexpr int kKeyLnFaceHalves = 2;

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

sfpi_inline sfpi::vFloat key_ln_rsqrt(sfpi::vFloat v) {
    sfpi::vUInt magic = sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::sFloat16b(0x5f37)));
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(magic - (sfpi::as<sfpi::vUInt>(v) >> 1));
    sfpi::vFloat nh = v * -0.5f;
    y = ((y * y) * nh + 1.5f) * y;
    y = ((y * y) * nh + 1.5f) * y;
    return y;
}

// dst_reg offset (from the 4-row group's base) of the group's vector k: tile k / 4, face (k / 2) % 2 of the face
// pair, column parity k % 2.
constexpr int key_ln_off(int k) { return (k >> 2) * 32 + ((k >> 1) & 1) * 8 + (k & 1); }

// Macro 0: the macro-scheduled load of x into LREG4 issues L16 = LREG6 * x + LREG7 on the MAD unit (template 0, VB
// = the loaded register) and stores L16 to x's address two instructions later. LREG6 / LREG7 hold the group's rstd
// and -mean * rstd.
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
    // UsesLoadMod0ForStore, WaitForElapsedInstructions for macro 0
    TTI_SFPCONFIG(0x110, 8, 1);
}

template <int K = 0>
sfpi_inline void key_ln_apply_macro() {
    if constexpr (K < kKeyLnRowVecs) {
        TTI_SFPLOADMACRO((0 << 2) | (KEY_LN_VD & 3), 0, ADDR_MOD_7, (2 * key_ln_off(K)) | (KEY_LN_VD >> 2));
        key_ln_apply_macro<K + 1>();
    } else {
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
}

template <std::uint32_t EPS_BITS>
inline void calculate_key_ln() {
    constexpr float eps = __builtin_bit_cast(float, EPS_BITS);
    constexpr float inv_n = 1.0f / static_cast<float>(::indexer_fused::kHeadDim);
    key_ln_macro_init();
#pragma GCC unroll 0
    for (int h = 0; h < kKeyLnFaceHalves; ++h) {
#pragma GCC unroll 0
        for (int q = 0; q < kKeyLnRowGroups; ++q) {
            sfpi::vFloat s0 = sfpi::dst_reg[key_ln_off(0)];
            sfpi::vFloat s1 = sfpi::dst_reg[key_ln_off(1)];
#pragma GCC unroll 16
            for (int k = 2; k < kKeyLnRowVecs; k += 2) {
                s0 += sfpi::dst_reg[key_ln_off(k)];
                s1 += sfpi::dst_reg[key_ln_off(k + 1)];
            }
            sfpi::vFloat m = key_ln_hsum(s0 + s1) * inv_n;
            sfpi::vFloat q0 = 0.0f, q1 = 0.0f;
#pragma GCC unroll 16
            for (int k = 0; k < kKeyLnRowVecs; k += 2) {
                sfpi::vFloat c0 = sfpi::dst_reg[key_ln_off(k)] - m;
                sfpi::vFloat c1 = sfpi::dst_reg[key_ln_off(k + 1)] - m;
                q0 = c0 * c0 + q0;
                q1 = c1 * c1 + q1;
            }
            sfpi::vFloat r = key_ln_rsqrt(key_ln_hsum(q0 + q1) * inv_n + eps);
            sfpi::l_reg[sfpi::LRegs::LReg6] = r;
            sfpi::l_reg[sfpi::LRegs::LReg7] = -m * r;
            key_ln_apply_macro();
            sfpi::dst_reg += 2;
        }
        // to face 2 (rows 16..31): 8 more dst_reg rows, in steps the increment encoding takes
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            sfpi::dst_reg += 2;
        }
    }
}

}  // namespace ckernel::sfpu
#endif

// API-style entry points, declared on every compute thread (the SFPU code above exists only under TRISC_MATH):
// key_ln_tile_init() once, then key_ln_tile<eps bits>() normalizes the 4-tile fp32 row in DEST[0..3] in place.
ALWI void key_ln_tile_init() { MATH_WORK((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>())); }

template <std::uint32_t EPS_BITS>
ALWI void key_ln_tile() {
    MATH_WORK((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_key_ln<EPS_BITS>, 0, VectorMode::RC_custom)));
}
