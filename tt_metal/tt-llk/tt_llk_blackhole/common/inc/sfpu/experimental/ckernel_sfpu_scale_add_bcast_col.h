// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// DST[data] = DST[data] * DST[col] + DST[data] on the SFPU, column 0 of the col tile broadcast across every column:
// one SFPMAD per data slot over the column-broadcast replay of ckernel_sfpu_binary_bcast.h. FP32 DEST only. MATH
// thread; pair with sfpu_bcast_col_init().

#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "ckernel_sfpu_binary_bcast.h"

namespace ckernel::sfpu
{

inline void _scale_add_bcast_col_row_band_(
    std::uint32_t bcast_col0_addr, std::uint32_t left_face_addr, std::uint32_t right_face_addr, std::uint32_t data_tile_offset, std::uint32_t out_tile_offset)
{
    constexpr InstrModLoadStore IM = InstrModLoadStore::DEFAULT;
    const std::uint32_t slot0      = left_face_addr;
    const std::uint32_t slot1      = left_face_addr + ODD_COLS_OFFSET;
    const std::uint32_t slot2      = right_face_addr;
    const std::uint32_t slot3      = right_face_addr + ODD_COLS_OFFSET;

    TT_SFPLOAD(LREG_BCAST, IM, ADDR_MOD_7, bcast_col0_addr);
    TTI_REPLAY(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST, 0, 0);
    _broadcast_stage3_with_data_prefetch_(data_tile_offset + slot0, data_tile_offset + slot1, data_tile_offset + slot2, data_tile_offset + slot3);

    TTI_SFPMAD(LREG_DATA0, LREG_BCAST, LREG_DATA0, LREG_DATA0, 0);
    TTI_SFPMAD(LREG_DATA1, LREG_BCAST, LREG_DATA1, LREG_DATA1, 0);
    TTI_SFPMAD(LREG_DATA2, LREG_BCAST, LREG_DATA2, LREG_DATA2, 0);
    TTI_SFPMAD(LREG_DATA3, LREG_BCAST, LREG_DATA3, LREG_DATA3, 0);

    TT_SFPSTORE(LREG_DATA0, IM, ADDR_MOD_7, out_tile_offset + slot0);
    TT_SFPSTORE(LREG_DATA1, IM, ADDR_MOD_7, out_tile_offset + slot1);
    TT_SFPSTORE(LREG_DATA2, IM, ADDR_MOD_7, out_tile_offset + slot2);
    TT_SFPSTORE(LREG_DATA3, IM, ADDR_MOD_7, out_tile_offset + slot3);
}

inline void _calculate_scale_add_bcast_col_(std::uint32_t dst_index_data, std::uint32_t dst_index_bcast, std::uint32_t dst_index_out)
{
    const std::uint32_t data_base  = dst_index_data * DEST_TILE_SIZE_RAW;
    const std::uint32_t bcast_base = dst_index_bcast * DEST_TILE_SIZE_RAW;
    const std::uint32_t out_base   = dst_index_out * DEST_TILE_SIZE_RAW;
    for (std::uint32_t band = 0; band < NUM_ROW_BANDS_PER_FACE_HALF; band++)
    {
        const std::uint32_t band_off = band * ROW_BAND_STRIDE;
        _scale_add_bcast_col_row_band_(bcast_base + FACE0_BASE + band_off, FACE0_BASE + band_off, FACE1_BASE + band_off, data_base, out_base);
    }
    for (std::uint32_t band = 0; band < NUM_ROW_BANDS_PER_FACE_HALF; band++)
    {
        const std::uint32_t band_off = band * ROW_BAND_STRIDE;
        _scale_add_bcast_col_row_band_(bcast_base + FACE2_BASE + band_off, FACE2_BASE + band_off, FACE3_BASE + band_off, data_base, out_base);
    }
}

} // namespace ckernel::sfpu
#endif
