// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Each rank decodes eight heads in the upper eight tile rows. Tile 0
// contains the left state, tile 1 its scale and tile 2 the right state.
// In a tree merge tile 3 supplies a second scale. For a new page, the
// current state already has the right scale. Retain distinct multiply
// and add operations to preserve all FP32 rounding points.
template <bool merge>
inline void cascade_pair(uint32_t, uint32_t, uint32_t) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    for (uint32_t band = 0; band < 2; ++band) {
        const uint32_t a = band * ROW_BAND_STRIDE;
        TT_SFPLOAD(LREG_BCAST, mode, ADDR_MOD_7, a + DEST_TILE_SIZE_RAW);
        TTI_REPLAY(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST, 0, 0);
        _broadcast_stage3_with_data_prefetch_(a, a + 2, a + 16, a + 18);
        TTI_SFPMUL(LREG_DATA0, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA0, 0);
        TTI_SFPMUL(LREG_DATA1, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA1, 0);
        TTI_SFPMUL(LREG_DATA2, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA2, 0);
        TTI_SFPMUL(LREG_DATA3, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA3, 0);
        if constexpr (merge) {
            TT_SFPLOAD(LREG_BCAST, mode, ADDR_MOD_7, a + 3 * DEST_TILE_SIZE_RAW);
            TTI_REPLAY(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST, 0, 0);
            _broadcast_stage3_preserve_data_();
        }
        const uint32_t b = a + 2 * DEST_TILE_SIZE_RAW;
        TT_SFPLOAD(LREG_TMP, mode, ADDR_MOD_7, b);
        TT_SFPLOAD(p_sfpu::LREG7, mode, ADDR_MOD_7, b + 2);
        if constexpr (merge) {
            TTI_SFPMUL(LREG_TMP, LREG_BCAST, p_sfpu::LCONST_0, LREG_TMP, 0);
            TTI_SFPMUL(p_sfpu::LREG7, LREG_BCAST, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);
        }
        TTI_SFPADD(LREG_DATA0, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA0, 0);
        TTI_SFPADD(LREG_DATA1, p_sfpu::LCONST_1, p_sfpu::LREG7, LREG_DATA1, 0);
        TT_SFPLOAD(LREG_TMP, mode, ADDR_MOD_7, b + 16);
        TT_SFPLOAD(p_sfpu::LREG7, mode, ADDR_MOD_7, b + 18);
        if constexpr (merge) {
            TTI_SFPMUL(LREG_TMP, LREG_BCAST, p_sfpu::LCONST_0, LREG_TMP, 0);
            TTI_SFPMUL(p_sfpu::LREG7, LREG_BCAST, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);
        }
        TTI_SFPADD(LREG_DATA2, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA2, 0);
        TTI_SFPADD(LREG_DATA3, p_sfpu::LCONST_1, p_sfpu::LREG7, LREG_DATA3, 0);
        TT_SFPSTORE(LREG_DATA0, mode, ADDR_MOD_7, a);
        TT_SFPSTORE(LREG_DATA1, mode, ADDR_MOD_7, a + 2);
        TT_SFPSTORE(LREG_DATA2, mode, ADDR_MOD_7, a + 16);
        TT_SFPSTORE(LREG_DATA3, mode, ADDR_MOD_7, a + 18);
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <bool merge>
inline void cascade_pair() {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, cascade_pair, (merge), 0, 1, 0, VectorMode::None)));
}
}  // namespace ckernel
