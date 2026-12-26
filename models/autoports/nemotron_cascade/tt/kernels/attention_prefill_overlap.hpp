// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// A head has four score tiles and a single max column. Broadcast
// each four-row maximum once and scale all four tiles while resident,
// preserving separate FP32 subtract and multiply for exact agreement.
template <uint32_t scale>
inline void cascade_center_scale(uint32_t scores, uint32_t peak, uint32_t) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, scale >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, scale & 0xffff);
    for (uint32_t band = 0; band < 8; ++band) {
        const uint32_t off = (band >> 2) * FACE2_BASE + (band & 3) * ROW_BAND_STRIDE;
        TT_SFPLOAD(LREG_BCAST, mode, ADDR_MOD_7, off + peak * DEST_TILE_SIZE_RAW);
        TTI_REPLAY(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST, 0, 0);
        const uint32_t data = off + scores * DEST_TILE_SIZE_RAW;
        _broadcast_stage3_with_data_prefetch_(data, data + 2, data + 16, data + 18);
        TTI_SFPMOV(0, LREG_BCAST, LREG_TMP, 1);
#pragma GCC unroll 4
        for (uint32_t tile = 0; tile < 4; ++tile) {
            const uint32_t a = data + tile * DEST_TILE_SIZE_RAW;
            if (tile != 0) {
                TT_SFPLOAD(LREG_DATA0, mode, ADDR_MOD_7, a);
                TT_SFPLOAD(LREG_DATA1, mode, ADDR_MOD_7, a + 2);
                TT_SFPLOAD(LREG_DATA2, mode, ADDR_MOD_7, a + 16);
                TT_SFPLOAD(LREG_DATA3, mode, ADDR_MOD_7, a + 18);
            }
            TTI_SFPADD(LREG_DATA0, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA0, 0);
            TTI_SFPADD(LREG_DATA1, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA1, 0);
            TTI_SFPADD(LREG_DATA2, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA2, 0);
            TTI_SFPADD(LREG_DATA3, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA3, 0);
            TTI_SFPMUL(LREG_DATA0, p_sfpu::LREG7, p_sfpu::LCONST_0, LREG_DATA0, 0);
            TTI_SFPMUL(LREG_DATA1, p_sfpu::LREG7, p_sfpu::LCONST_0, LREG_DATA1, 0);
            TTI_SFPMUL(LREG_DATA2, p_sfpu::LREG7, p_sfpu::LCONST_0, LREG_DATA2, 0);
            TTI_SFPMUL(LREG_DATA3, p_sfpu::LREG7, p_sfpu::LCONST_0, LREG_DATA3, 0);
            TT_SFPSTORE(LREG_DATA0, mode, ADDR_MOD_7, a);
            TT_SFPSTORE(LREG_DATA1, mode, ADDR_MOD_7, a + 2);
            TT_SFPSTORE(LREG_DATA2, mode, ADDR_MOD_7, a + 16);
            TT_SFPSTORE(LREG_DATA3, mode, ADDR_MOD_7, a + 18);
        }
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <uint32_t scale>
inline void cascade_center_scale(uint32_t scores, uint32_t peak) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, cascade_center_scale, (scale), scores, peak, scores, VectorMode::None)));
}
}  // namespace ckernel

namespace cascade_prefill {
// A complete page has no future keys. Retain its 32 x 128 QK
// product in FP32 DEST through the maximum and exponential. Only
// the probabilities that feed P @ V are materialized in L1.
template <uint32_t q, uint32_t k, uint32_t scores, uint32_t factor, uint32_t scale>
inline void score_page(uint32_t state, uint32_t next, bool initial) {
    cb_wait_front(k, 16);
    if (!initial) {
        cb_wait_front(state, heads);
        cb_reserve_back(factor, heads);
    }
    cb_reserve_back(scores, heads * 4);
    cb_reserve_back(next, heads);
    cb_reserve_back(next + 1, heads);
    pack_reconfig_data_format(scores);
    reconfig_data_format(k, q);
    matmul_block_init<true>(q, k, true, 4, 1, 4);
    tile_regs_acquire();
    matmul_block_k<true>(q, k, 0, 0, 0, true, 4, 1, 4, 4, 4);
    for (uint32_t h = 0; h < heads; ++h) {
        const uint32_t curr = (h & 1) * 4;
        const uint32_t peak = 4 - curr;
        const uint32_t prev = peak + 1;
        binary_max_tile_init();
        binary_max_tile(curr, curr + 1, peak);
        binary_max_tile(peak, curr + 2, peak);
        binary_max_tile(peak, curr + 3, peak);
        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
        sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(peak);
        if (!initial) {
            reconfig_data_format_srca(state);
            copy_init(state);
            copy_tile(state, h, prev);
            binary_max_tile_init();
            binary_max_tile(peak, prev, peak, VectorMode::C);
        }
        sfpu_bcast_col_init();
        ckernel::cascade_center_scale<scale>(curr, peak);
        if (!initial) {
            sub_binary_tile_init();
            sub_binary_tile(prev, peak, prev, VectorMode::C);
            binop_with_scalar_tile_init();
            mul_unary_tile(prev, scale, VectorMode::C);
            exp_tile_init<false>();
            MATH((exp_tile_first_column<false, 0x3F80>(prev)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(peak, next);
        if (!initial) {
            pack_tile(prev, factor);
        }

        // Keep the current four QK tiles untouched. After PACK has
        // drained max and factor, free just the other half for MATH.
        if (h + 1 < heads) {
            PACK(TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK));
            PACK(TT_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, peak / 4));
            PACK((_llk_packer_set_math_semaphore_<p_stall::NONE>()));
            tile_regs_acquire();
            reconfig_data_format(k, q);
            matmul_block_init<true>(q, k, true, 4, 1, 4);
            matmul_block_k<true>(q, k, (h + 1) * 4, 0, peak, true, 4, 1, 4, 4, 4);
            tile_regs_commit();
        }
        // PACK only uses the opposite half. Keep full-precision
        // exponentials and the existing L1 denominator accumulation.
        exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, true>();
        for (uint32_t j = 0; j < 4; ++j) {
            exp_packthread_tile<false, false, InputClamping::ClampToNegative, 32, true>(curr + j, VectorMode::None);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        PACK((llk_pack_relu_config(ReluConfig::zero())));
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(curr + j, scores);
        }
        pack_tile<true>(curr, next + 1, h);
        PACK((llk_pack_reconfig_l1_acc(1)));
        for (uint32_t j = 1; j < 4; ++j) {
            pack_tile<true>(curr + j, next + 1, h);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        PACK((llk_pack_relu_config(ReluConfig::none())));
        if (h + 1 < heads) {
            // QK in the second half must remain valid. Math will consume
            // it after the final writes into the denominator have drained.
            tile_regs_wait();
            PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
            tile_regs_acquire();
        } else {
            tile_regs_release();
        }
    }
    cb_pop_front(k, 16);
    if (!initial) {
        cb_pop_front(state, heads);
        cb_push_back(factor, heads);
    }
    cb_push_back(scores, heads * 4);
    cb_push_back(next, heads);
    cb_push_back(next + 1, heads);
}

}  // namespace cascade_prefill
