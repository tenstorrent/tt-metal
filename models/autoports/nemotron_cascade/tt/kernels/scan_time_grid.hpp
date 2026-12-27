// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Rows beyond a counted tail have dt=0. Their projected B may carry
// arbitrary padding, which must not influence a shared grid exponent.
template <int bands>
inline void mask_carry_decay() {
#pragma GCC unroll 2
    for (int i = 0; i < bands; ++i) {
        const sfpi::vFloat dt = sfpi::dst_reg[32];
        sfpi::vFloat scale = sfpi::dst_reg[0];
        v_if(dt == 0.0f) { scale = 0.0f; }
        v_endif;
        sfpi::dst_reg[0] = scale;
        sfpi::dst_reg++;
    }
}

// A four-row band occupies four LRegs covering even and odd columns
// of the two faces. Load eight rows, fold absolute maxima in pairs,
// then use a register transpose to put the four remaining row groups
// in LRegs 0..3. All 32 channels reduce independently.
template <int base>
inline void carry_peaks() {
    constexpr auto format = InstrModLoadStore::DEFAULT;
    constexpr auto max_op = sfpi::SFPSWAP_MOD1_VEC_MIN_MAX;
    TTI_SFPLOAD(0, format, ADDR_MOD_7, base);
    TTI_SFPLOAD(1, format, ADDR_MOD_7, base + 2);
    TTI_SFPLOAD(2, format, ADDR_MOD_7, base + 16);
    TTI_SFPLOAD(3, format, ADDR_MOD_7, base + 18);
    TTI_SFPLOAD(4, format, ADDR_MOD_7, base + 4);
    TTI_SFPLOAD(5, format, ADDR_MOD_7, base + 6);
    TTI_SFPLOAD(6, format, ADDR_MOD_7, base + 20);
    TTI_SFPLOAD(7, format, ADDR_MOD_7, base + 22);
    TTI_SFPABS(0, 0, 0, sfpi::SFPABS_MOD1_FLOAT);
    TTI_SFPABS(0, 1, 1, sfpi::SFPABS_MOD1_FLOAT);
    TTI_SFPABS(0, 2, 2, sfpi::SFPABS_MOD1_FLOAT);
    TTI_SFPABS(0, 3, 3, sfpi::SFPABS_MOD1_FLOAT);
    TTI_SFPABS(0, 4, 4, sfpi::SFPABS_MOD1_FLOAT);
    TTI_SFPABS(0, 5, 5, sfpi::SFPABS_MOD1_FLOAT);
    TTI_SFPABS(0, 6, 6, sfpi::SFPABS_MOD1_FLOAT);
    TTI_SFPABS(0, 7, 7, sfpi::SFPABS_MOD1_FLOAT);
    TTI_SFPSWAP(0, 0, 4, max_op);
    TTI_SFPSWAP(0, 1, 5, max_op);
    TTI_SFPSWAP(0, 2, 6, max_op);
    TTI_SFPSWAP(0, 3, 7, max_op);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSWAP(0, 0, 1, max_op);
    TTI_SFPSWAP(0, 2, 3, max_op);
    TTI_SFPSWAP(0, 0, 2, max_op);
    TTI_SFPMOV(0, 0, 1, 0);
    TTI_SFPMOV(0, 0, 2, 0);
    TTI_SFPMOV(0, 0, 3, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(0, format, ADDR_MOD_7, base + 64);
    TTI_SFPSTORE(1, format, ADDR_MOD_7, base + 66);
    TTI_SFPSTORE(2, format, ADDR_MOD_7, base + 80);
    TTI_SFPSTORE(3, format, ADDR_MOD_7, base + 82);
    TTI_SFPSTORE(0, format, ADDR_MOD_7, base + 68);
    TTI_SFPSTORE(1, format, ADDR_MOD_7, base + 70);
    TTI_SFPSTORE(2, format, ADDR_MOD_7, base + 84);
    TTI_SFPSTORE(3, format, ADDR_MOD_7, base + 86);
}

template <int bits>
__attribute__((noinline, noclone)) void carry_column_grid() {
    carry_peaks<0>();
    carry_peaks<8>();
    carry_peaks<32>();
    carry_peaks<40>();
#pragma GCC unroll 4
    for (int i = 0; i < 32; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat peak = sfpi::dst_reg[32];
        const sfpi::vFloat offset = sfpi::addexp(sfpi::copyexp(sfpi::vFloat(1.5f), peak), 23 - bits);
        sfpi::vFloat high = (x + offset) - offset;
#ifdef SCAN_CLIP
        if constexpr (bits == 5) {
            const sfpi::vFloat limit = sfpi::copyexp(sfpi::vFloat(1.96875f), peak);
            high = sfpi::min(limit, sfpi::max(-limit, high));
        }
#endif
        sfpi::dst_reg[0] = high;
        sfpi::dst_reg[32] = x - high;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
