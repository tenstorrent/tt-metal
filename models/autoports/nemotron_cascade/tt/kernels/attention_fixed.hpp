// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// For a stationary maximum the legacy degree-four polynomial in
// ckernel_sfpu_sdpa.h evaluates to its constant term, 0x3f800001.
// Preserve both rounding points when applying this known factor.
// MATH has 16 replay slots. Process pairs of vectors in 11 slots.
template <uint32_t old_tile, uint32_t new_tile, uint32_t count>
inline void cascade_fixed_add(uint32_t, uint32_t, uint32_t) {
    static_assert(old_tile + count <= 8 && new_tile + count <= 8);
    constexpr uint32_t width = 11;
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG4, 0x3f800001u>();
    load_replay_buf<Exec>(0, width, [] {
        constexpr auto mode = InstrModLoadStore::DEFAULT;
        constexpr uint32_t source = old_tile * DEST_TILE_SIZE_RAW;
        constexpr uint32_t output = new_tile * DEST_TILE_SIZE_RAW;
        TTI_SFPLOAD(p_sfpu::LREG0, mode, ADDR_MOD_7, source);
        TTI_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, source + 2);
        TTI_SFPLOAD(p_sfpu::LREG2, mode, ADDR_MOD_7, output);
        TTI_SFPLOAD(p_sfpu::LREG3, mode, ADDR_MOD_7, output + 2);
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG1, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, mode, ADDR_MOD_7, output);
        TTI_SFPSTORE(p_sfpu::LREG1, mode, ADDR_MOD_7, output + 2);
        TTI_INCRWC(0, 4, 0, 0);
    });
    for (uint32_t i = 1; i < count * 16; ++i) {
        TTI_REPLAY(0, width, 0, 0);
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <uint32_t old_tile, uint32_t new_tile, uint32_t count>
inline void cascade_fixed_add() {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        cascade_fixed_add,
        (old_tile, new_tile, count),
        old_tile,
        new_tile,
        new_tile,
        VectorMode::None)));
}
}  // namespace ckernel
