// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if (GQA_SUM_PROBE & 16)
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// A head has four score tiles and a single max column. Broadcast
// each four-row maximum once and scale all four tiles while resident,
// preserving separate FP32 subtract and multiply for exact agreement.
template <uint32_t scale>
inline void cascade_center_scale(uint32_t, uint32_t, uint32_t) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, scale >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, scale & 0xffff);
    for (uint32_t band = 0; band < 8; ++band) {
        const uint32_t off = (band >> 2) * FACE2_BASE + (band & 3) * ROW_BAND_STRIDE;
        TT_SFPLOAD(LREG_BCAST, mode, ADDR_MOD_7, off + 4 * DEST_TILE_SIZE_RAW);
        TTI_REPLAY(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST, 0, 0);
        _broadcast_stage3_with_data_prefetch_(off, off + 2, off + 16, off + 18);
        TTI_SFPMOV(0, LREG_BCAST, LREG_TMP, 1);
#pragma GCC unroll 4
        for (uint32_t tile = 0; tile < 4; ++tile) {
            const uint32_t a = off + tile * DEST_TILE_SIZE_RAW;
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
inline void cascade_center_scale() {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, cascade_center_scale, (scale), 0, 4, 0, VectorMode::None)));
}
}  // namespace ckernel
#endif

namespace cascade_prefill {
// A complete page has no future keys. Retain its 32 x 128 QK
// product in FP32 DEST through the maximum and exponential. Only
// the probabilities that feed P @ V are materialized in L1.
template <uint32_t q, uint32_t k, uint32_t scores, uint32_t factor, uint32_t scale>
inline void score_page(uint32_t state, uint32_t next, bool initial) {
    cb_wait_front(k, 16);
    if (!initial) {
        cb_wait_front(state, heads);
#if (GQA_SUM_PROBE & 8)
        cb_wait_front(state + 1, heads);
#endif
        cb_reserve_back(factor, heads);
    }
    cb_reserve_back(scores, heads * 4);
    cb_reserve_back(next, heads);
    cb_reserve_back(next + 1, heads);
    pack_reconfig_data_format(scores);
    for (uint32_t h = 0; h < heads; ++h) {
        reconfig_data_format(k, q);
#if (GQA_SUM_PROBE & 1)
        matmul_block_init<true>(q, k, true, 4, 1, 4);
        tile_regs_acquire();
        matmul_block_k<true>(q, k, h * 4, 0, 0, true, 4, 1, 4, 4, 4);
#else
        matmul_block_init(q, k, true, 4, 1, 4);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
            matmul_block(q, k, h * 4 + i, i * 4, 0, true, 4, 1, 4);
        }
#endif
        binary_max_tile_init();
        binary_max_tile(0, 1, 4);
        binary_max_tile(4, 2, 4);
        binary_max_tile(4, 3, 4);
        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
        sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(4);
        if (!initial) {
            reconfig_data_format_srca(state);
            copy_init(state);
            copy_tile(state, h, 5);
#if (GQA_SUM_PROBE & 8)
            copy_tile(state + 1, h, 7);
#endif
            binary_max_tile_init();
            binary_max_tile(4, 5, 4, VectorMode::C);
        }
        sfpu_bcast_col_init();
#if (GQA_SUM_PROBE & 16)
        ckernel::cascade_center_scale<scale>();
#else
        for (uint32_t j = 0; j < 4; ++j) {
            sfpu_sub_bcast_col(j, 4);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_unary_tile(j, scale);
        }
#endif
        exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
        for (uint32_t j = 0; j < 4; ++j) {
            exp_tile<false, false, InputClamping::ClampToNegative, 32>(j, VectorMode::None);
        }
        if (!initial) {
            sub_binary_tile_init();
            sub_binary_tile(5, 4, 5, VectorMode::C);
            binop_with_scalar_tile_init();
            mul_unary_tile(5, scale, VectorMode::C);
            exp_tile_init<false>();
            MATH((exp_tile_first_column<false, 0x3F80>(5)));
        }
#if (GQA_SUM_PROBE & 8)
        // Keep the four score tiles intact for P @ V. Combine their
        // column sums and the scaled old denominator in the two spare
        // FP32 DEST tiles before the first pack.
        add_binary_tile_init();
        add_binary_tile(0, 1, 6);
        add_binary_tile(6, 2, 6);
        add_binary_tile(6, 3, 6);
        if (!initial) {
            sfpu_bcast_col_init();
            sfpu_mul_bcast_col(7, 5);
            add_binary_tile_init();
            add_binary_tile(7, 6, 6);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(4, next);
        if (!initial) {
            pack_tile(5, factor);
        }
        PACK((llk_pack_relu_config(ReluConfig::zero())));
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, scores);
        }
#if (GQA_SUM_PROBE & 8)
        pack_tile(6, next + 1);
#else
        pack_tile<true>(0, next + 1, h);
        PACK((llk_pack_reconfig_l1_acc(1)));
        for (uint32_t j = 1; j < 4; ++j) {
            pack_tile<true>(j, next + 1, h);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
#endif
        PACK((llk_pack_relu_config(ReluConfig::none())));
        tile_regs_release();
    }
    cb_pop_front(k, 16);
    if (!initial) {
        cb_pop_front(state, heads);
#if (GQA_SUM_PROBE & 8)
        cb_pop_front(state + 1, heads);
#endif
        cb_push_back(factor, heads);
    }
    cb_push_back(scores, heads * 4);
    cb_push_back(next, heads);
    cb_push_back(next + 1, heads);
}

// Keep the P @ V product in DEST while applying the rescaled
// numerator from the preceding pages. Apply the same rescaling to
// the full tile of column sums before their final row reduction.
template <uint32_t scores, uint32_t v, uint32_t factor>
inline void output_page(uint32_t state, uint32_t next, bool initial) {
    const auto old = state + 2, out = next + 2;
    cb_wait_front(v, 16);
    cb_wait_front(scores, heads * 4);
    if (!initial) {
        cb_wait_front(factor, heads);
        cb_wait_front(old, heads * 4);
#if (GQA_SUM_PROBE & 4)
        cb_wait_front(state + 1, heads);
        cb_wait_front(next + 1, heads);
#endif
    }
    cb_reserve_back(out, heads * 4);
    pack_reconfig_data_format(out);
    for (uint32_t h = 0; h < heads; ++h) {
        reconfig_data_format(v, scores);
#if (GQA_SUM_PROBE & 1)
        matmul_block_init<true>(scores, v, false, 4, 1, 4);
        tile_regs_acquire();
        matmul_block_k<true>(scores, v, h * 4, 0, 0, false, 4, 1, 4, 4, 4);
#else
        matmul_block_init(scores, v, false, 4, 1, 4);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
            matmul_block(scores, v, h * 4 + i, i * 4, 0, false, 4, 1, 4);
        }
#endif
        if (!initial) {
            reconfig_data_format_srca(factor);
            copy_init(factor);
            copy_tile(factor, h, 4);
#if (GQA_SUM_PROBE & 2)
            for (uint32_t j = 0; j < 4; j += 2) {
                copy_tile(old, h * 4 + j, 5);
                copy_tile(old, h * 4 + j + 1, 6);
                sfpu_bcast_col_init();
                sfpu_mul_bcast_col(5, 4);
                sfpu_mul_bcast_col(6, 4);
                add_binary_tile_init();
                add_binary_tile(5, j, j);
                add_binary_tile(6, j + 1, j + 1);
            }
#else
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(old, h * 4 + j, 5);
                sfpu_bcast_col_init();
                sfpu_mul_bcast_col(5, 4);
                add_binary_tile_init();
                add_binary_tile(5, j, j);
            }
#endif
#if (GQA_SUM_PROBE & 4)
            // Slots 5 and 6 retire after the last numerator update.
            copy_tile(state + 1, h, 5);
            copy_tile(next + 1, h, 6);
            sfpu_bcast_col_init();
            sfpu_mul_bcast_col(5, 4);
            add_binary_tile_init();
            add_binary_tile(5, 6, 6);
#endif
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, out);
        }
#if (GQA_SUM_PROBE & 4)
        if (!initial) {
            pack_tile(6, next + 1);
        }
#endif
        tile_regs_release();
    }
    cb_pop_front(v, 16);
    cb_pop_front(scores, heads * 4);
    cb_push_back(out, heads * 4);
    if (!initial) {
        cb_pop_front(old, heads * 4);
#if (GQA_SUM_PROBE & 4)
        cb_pop_front(state + 1, heads);
        cb_pop_front(factor, heads);
        cb_pop_front(next + 1, heads);
        cb_reserve_back(next + 1, heads);
        cb_push_back(next + 1, heads);
#elif (GQA_SUM_PROBE & 8)
        cb_pop_front(factor, heads);
#else
        online_mul_add_fp32<heads, 1, true, true>(state + 1, factor, next + 1);
#endif
    }
}
}  // namespace cascade_prefill
