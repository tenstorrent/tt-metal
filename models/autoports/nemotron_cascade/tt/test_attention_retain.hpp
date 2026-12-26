// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Broadcast one first-column vector of four rows. LREG6 contains
// the mask until the last broadcast. The original column-broadcast
// helper reserves LREG0 and LREG2 as temporaries.
template <uint32_t offset, uint32_t target>
inline void cascade_save_band() {
    TTI_SFPLOAD(LREG_BCAST, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset);
    TTI_REPLAY(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST, 0, 0);
    _broadcast_stage3_preserve_data_();
    TTI_SFPMOV(0, LREG_BCAST, target, 0);
}

template <bool merge>
inline void cascade_save_factors(uint32_t, uint32_t, uint32_t) {
    constexpr uint32_t left = merge ? 0 : 2 * DEST_TILE_SIZE_RAW;
    cascade_save_band<left, p_sfpu::LREG4>();
    cascade_save_band<left + ROW_BAND_STRIDE, p_sfpu::LREG5>();
    if constexpr (merge) {
        cascade_save_band<DEST_TILE_SIZE_RAW, p_sfpu::LREG7>();
        cascade_save_band<DEST_TILE_SIZE_RAW + ROW_BAND_STRIDE, p_sfpu::LREG6>();
    }
}

// Source tiles 0 and 1 (or 2 and 3) are adjacent. The low tile
// receives a rounded left product plus the rounded right product.
// Process two independent vectors together to cover instruction latency.
template <bool merge, uint32_t offset, uint32_t left, uint32_t right>
inline void cascade_apply_two() {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    TTI_SFPLOAD(p_sfpu::LREG0, mode, ADDR_MOD_7, offset);
    TTI_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, offset + 2);
    TTI_SFPLOAD(p_sfpu::LREG2, mode, ADDR_MOD_7, offset + DEST_TILE_SIZE_RAW);
    TTI_SFPLOAD(p_sfpu::LREG3, mode, ADDR_MOD_7, offset + DEST_TILE_SIZE_RAW + 2);
    TTI_SFPMUL(p_sfpu::LREG0, left, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMUL(p_sfpu::LREG1, left, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    if constexpr (merge) {
        TTI_SFPMUL(p_sfpu::LREG2, right, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        TTI_SFPMUL(p_sfpu::LREG3, right, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    }
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG1, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, mode, ADDR_MOD_7, offset);
    TTI_SFPSTORE(p_sfpu::LREG1, mode, ADDR_MOD_7, offset + 2);
}

template <bool merge, uint32_t base>
inline void cascade_apply_one() {
    cascade_apply_two<merge, base, p_sfpu::LREG4, p_sfpu::LREG7>();
    cascade_apply_two<merge, base + 16, p_sfpu::LREG4, p_sfpu::LREG7>();
    cascade_apply_two<merge, base + ROW_BAND_STRIDE, p_sfpu::LREG5, p_sfpu::LREG6>();
    cascade_apply_two<merge, base + ROW_BAND_STRIDE + 16, p_sfpu::LREG5, p_sfpu::LREG6>();
}

template <bool merge, bool pair>
inline void cascade_apply_factors(uint32_t, uint32_t, uint32_t) {
    cascade_apply_one<merge, 0>();
    if constexpr (pair) {
        cascade_apply_one<merge, 2 * DEST_TILE_SIZE_RAW>();
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <bool merge>
inline void cascade_save_factors() {
    sfpu_bcast_col_init();
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, cascade_save_factors, (merge), 0, 1, 0, VectorMode::None)));
}

template <bool merge, bool pair>
inline void cascade_apply_factors() {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, cascade_apply_factors, (merge, pair), 0, 1, 0, VectorMode::None)));
}
}  // namespace ckernel

namespace cascade_attention {
// Only raw FP32 copy, synchronization and pack instructions may
// intervene between saving factors and applying the final pair.
template <bool merge>
inline void update_values(uint32_t left, uint32_t right, uint32_t output) {
    for (uint32_t j = 0; j < 4; j += 2) {
        tile_regs_acquire();
        copy_tile(left, j, 0);
        copy_tile(right, j, 1);
        copy_tile(left, j + 1, 2);
        copy_tile(right, j + 1, 3);
        ckernel::cascade_apply_factors<merge, true>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, output);
        pack_tile(2, output);
        tile_regs_release();
    }
}
}  // namespace cascade_attention

namespace cascade_attention {
inline void update_page(uint32_t state, uint32_t factor, uint32_t next) {
    const uint32_t l = state + 1, o = state + 2;
    const uint32_t next_l = next + 1, next_o = next + 2;
    cb_wait_front(factor, 1);
    cb_wait_front(l, 1);
    cb_wait_front(o, 4);
    cb_wait_front(next_l, 1);
    cb_wait_front(next_o, 4);
    reconfig_data_format_srca(l);
    copy_init(l);
    pack_reconfig_data_format(next_l);
    PACK((llk_pack_reconfig_l1_acc(false)));
    tile_regs_acquire();
    copy_tile(factor, 0, 2);
    copy_tile(l, 0, 0);
    copy_tile(next_l, 0, 1);
    ckernel::cascade_save_factors<false>();
    ckernel::cascade_apply_factors<false, false>();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, next_l);
    tile_regs_release();
    update_values<false>(o, next_o, next_o);
    cb_pop_front(l, 1);
    cb_pop_front(o, 4);
    cb_pop_front(factor, 1);
    cb_pop_front(next_l, 1);
    cb_pop_front(next_o, 4);
    cb_reserve_back(next_l, 1);
    cb_reserve_back(next_o, 4);
    cb_push_back(next_l, 1);
    cb_push_back(next_o, 4);
}
}  // namespace cascade_attention
