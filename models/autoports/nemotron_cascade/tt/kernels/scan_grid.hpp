// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// Interleave the independent K8 reductions. Alternating shifts on
// L4 and L6 leave two issue cycles between uses of a shifted result.
template <int n>
inline void scan_max_step() {
    constexpr auto rotate = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;
    TTI_SFPSHFT2(0, 0, 4, rotate);
    TTI_SFPSHFT2(0, 1, 6, rotate);
#pragma GCC unroll 4
    for (int j = 1; j < n; ++j) {
        TTI_SFPSHFT2(0, 4, 4, rotate);
        TTI_SFPSHFT2(0, 6, 6, rotate);
    }
    TTI_SFPSWAP(0, 0, 4, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSWAP(0, 1, 6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
}

template <int bits>
__attribute__((noinline, noclone)) void scan_grid_face() {
    static_assert(bits >= 1 && bits <= 6 && FACE_SPLIT_K == 8);
    constexpr auto format = InstrModLoadStore::DEFAULT;
    TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_USHORT, 8);
    TTI_SFPAND(15, 5, 5, 1);                              // K8 selection from TileId
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x3fc0);  // 1.5
#pragma GCC unroll 1
    for (int i = 0; i < 4; ++i) {
        TTI_SFPLOAD(3, format, ADDR_MOD_7, 0);
        TTI_SFPLOAD(2, format, ADDR_MOD_7, 2);
        TTI_SFPABS(0, 3, 0, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, 2, 1, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPSWAP(0, 0, 1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSETCC(0, 5, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
        TTI_SFPMOV(0, 0, 1, 2);  // unconditional copy
        TTI_SFPMOV(0, p_sfpu::LCONST_0, 1, 0);
        TTI_SFPCOMPC(0, 0, 0, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, 0, 0);
        TTI_SFPENCC(3, 0, 0, 10);
        scan_max_step<1>();
        scan_max_step<2>();
        scan_max_step<4>();
        // Upper channels have the L0 maximum, lower channels L1.
        TTI_SFPSETCC(0, 5, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPMOV(0, 1, 0, 0);
        TTI_SFPENCC(3, 0, 0, 10);
#ifdef SCAN_CLIP
        if constexpr (bits == 5) {
            TTI_SFPLOADI(4, sfpi::SFPLOADI_MOD0_FLOATB, 0x3ffc);  // 2 - 1/32
            TTI_SFPMOV(0, 0, 6, 0);
            TTI_SFPSETEXP(0, 4, 6, sfpi::SFPSETEXP_MOD1_CPY);
        }
#endif
        TTI_SFPSETEXP(0, 7, 0, sfpi::SFPSETEXP_MOD1_CPY);
        TTI_SFPDIVP2(23 - bits, 0, 0, sfpi::SFPSDIVP2_MOD1_ADD);
        // Keep the two binary32 additions distinct to match the
        // standard split. The low terms share the next Dst tile.
        constexpr auto one = p_sfpu::LCONST_1;
        TTI_SFPADD(one, 3, 0, 1, 0);
        TTI_SFPADD(one, 0, 1, 1, 1);
        TTI_SFPADD(one, 2, 0, 4, 0);
        TTI_SFPADD(one, 0, 4, 0, 1);
#ifdef SCAN_CLIP
        if constexpr (bits == 5) {
            // L6 holds the largest permitted high magnitude. Keep
            // max(high, -limit) then min(high, limit) for both outputs.
            constexpr auto max_op = sfpi::SFPSWAP_MOD1_VEC_MIN_MAX;
            TTI_SFPMOV(0, 6, 4, 1);
            TTI_SFPSWAP(0, 1, 4, max_op);
            TTI_SFPMOV(0, 6, 4, 1);
            TTI_SFPSWAP(0, 0, 4, max_op);
            TTI_SFPMOV(0, 6, 4, 0);
            TTI_SFPSWAP(0, 4, 1, max_op);
            TTI_SFPSWAP(0, 6, 0, max_op);
        }
#endif
        TTI_SFPSTORE(1, format, ADDR_MOD_7, 0);
        TTI_SFPSTORE(0, format, ADDR_MOD_7, 2);
        TTI_SFPADD(one, 1, 3, 1, 1);
        TTI_SFPSTORE(1, format, ADDR_MOD_7, 64);
        TTI_SFPADD(one, 0, 2, 0, 1);
        TTI_SFPSTORE(0, format, ADDR_MOD_7, 66);
        TTI_INCRWC(0, 4, 0, 0);
    }
}
}  // namespace ckernel::sfpu
#endif
