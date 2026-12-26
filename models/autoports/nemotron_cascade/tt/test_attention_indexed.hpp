// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Apply the online correction to one or two tiles sharing the
// same factor. The separate multiply and add match prior rounding.
template <uint32_t current>
inline void cascade_finish_band() {
    constexpr uint32_t output = current * DEST_TILE_SIZE_RAW;
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    TTI_SFPMUL(LREG_DATA0, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA0, 0);
    TTI_SFPMUL(LREG_DATA1, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA1, 0);
    TTI_SFPMUL(LREG_DATA2, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA2, 0);
    TTI_SFPMUL(LREG_DATA3, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA3, 0);
    TTI_SFPLOAD(LREG_TMP, mode, ADDR_MOD_7, output);
    TTI_SFPLOAD(p_sfpu::LREG7, mode, ADDR_MOD_7, output + 2);
    TTI_SFPADD(LREG_DATA0, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA0, 0);
    TTI_SFPADD(LREG_DATA1, p_sfpu::LCONST_1, p_sfpu::LREG7, LREG_DATA1, 0);
    TTI_SFPLOAD(LREG_TMP, mode, ADDR_MOD_7, output + 16);
    TTI_SFPLOAD(p_sfpu::LREG7, mode, ADDR_MOD_7, output + 18);
    TTI_SFPADD(LREG_DATA2, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA2, 0);
    TTI_SFPADD(LREG_DATA3, p_sfpu::LCONST_1, p_sfpu::LREG7, LREG_DATA3, 0);
    TTI_SFPSTORE(LREG_DATA0, mode, ADDR_MOD_7, output);
    TTI_SFPSTORE(LREG_DATA1, mode, ADDR_MOD_7, output + 2);
    TTI_SFPSTORE(LREG_DATA2, mode, ADDR_MOD_7, output + 16);
    TTI_SFPSTORE(LREG_DATA3, mode, ADDR_MOD_7, output + 18);
}

// Same live slots and arithmetic as the production correction. The
// row counter advances between bands, so every operand can use an
// immediate address in an SFPU instruction.
template <uint32_t tiles, uint32_t current>
inline void cascade_rescale_add(uint32_t, uint32_t, uint32_t) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    constexpr uint32_t src = 5 * DEST_TILE_SIZE_RAW;
    for (uint32_t band = 0; band < 8; ++band) {
        TTI_SFPLOAD(LREG_BCAST, mode, ADDR_MOD_7, 4 * DEST_TILE_SIZE_RAW);
        TTI_REPLAY(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST, 0, 0);
        _broadcast_stage3_with_data_prefetch_(src, src + 2, src + 16, src + 18);
        cascade_finish_band<current>();
        if constexpr (tiles == 2) {
            constexpr uint32_t second = 6 * DEST_TILE_SIZE_RAW;
            TTI_SFPLOAD(LREG_DATA0, mode, ADDR_MOD_7, second);
            TTI_SFPLOAD(LREG_DATA1, mode, ADDR_MOD_7, second + 2);
            TTI_SFPLOAD(LREG_DATA2, mode, ADDR_MOD_7, second + 16);
            TTI_SFPLOAD(LREG_DATA3, mode, ADDR_MOD_7, second + 18);
            cascade_finish_band<current + 1>();
        }
        TTI_INCRWC(0, 4, 0, 0);
        if (band == 3) {
            TTI_INCRWC(0, 8, 0, 0);
            TTI_INCRWC(0, 8, 0, 0);
        }
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <uint32_t tiles>
inline void cascade_rescale_add(uint32_t current) {
    if constexpr (tiles == 1) {
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, cascade_rescale_add, (1, 6), 5, 4, 6, VectorMode::None)));
    } else if (current == 0) {
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, cascade_rescale_add, (2, 0), 5, 4, 0, VectorMode::None)));
    } else {
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, cascade_rescale_add, (2, 2), 5, 4, 2, VectorMode::None)));
    }
}
}  // namespace ckernel
