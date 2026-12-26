// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#if (GQA_ADD_PROBE & 1)
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Apply the online correction to one or two tiles sharing the
// same factor. The separate multiply and add match prior rounding.
template <uint32_t tiles>
inline void cascade_rescale_add(uint32_t previous, uint32_t factor, uint32_t current) {
    constexpr auto mode = InstrModLoadStore::DEFAULT;
    for (uint32_t band = 0; band < 8; ++band) {
        const uint32_t off = (band >> 2) * FACE2_BASE + (band & 3) * ROW_BAND_STRIDE;
        const uint32_t src = off + previous * DEST_TILE_SIZE_RAW;
        TT_SFPLOAD(LREG_BCAST, mode, ADDR_MOD_7, off + factor * DEST_TILE_SIZE_RAW);
        TTI_REPLAY(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST, 0, 0);
        _broadcast_stage3_with_data_prefetch_(src, src + 2, src + 16, src + 18);
#pragma GCC unroll 2
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            if (tile) {
                const uint32_t a = src + tile * DEST_TILE_SIZE_RAW;
                TT_SFPLOAD(LREG_DATA0, mode, ADDR_MOD_7, a);
                TT_SFPLOAD(LREG_DATA1, mode, ADDR_MOD_7, a + 2);
                TT_SFPLOAD(LREG_DATA2, mode, ADDR_MOD_7, a + 16);
                TT_SFPLOAD(LREG_DATA3, mode, ADDR_MOD_7, a + 18);
            }
            const uint32_t output = off + (current + tile) * DEST_TILE_SIZE_RAW;
            TTI_SFPMUL(LREG_DATA0, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA0, 0);
            TTI_SFPMUL(LREG_DATA1, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA1, 0);
            TTI_SFPMUL(LREG_DATA2, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA2, 0);
            TTI_SFPMUL(LREG_DATA3, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA3, 0);
            TT_SFPLOAD(LREG_TMP, mode, ADDR_MOD_7, output);
            TT_SFPLOAD(p_sfpu::LREG7, mode, ADDR_MOD_7, output + 2);
            TTI_SFPADD(LREG_DATA0, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA0, 0);
            TTI_SFPADD(LREG_DATA1, p_sfpu::LCONST_1, p_sfpu::LREG7, LREG_DATA1, 0);
            TT_SFPLOAD(LREG_TMP, mode, ADDR_MOD_7, output + 16);
            TT_SFPLOAD(p_sfpu::LREG7, mode, ADDR_MOD_7, output + 18);
            TTI_SFPADD(LREG_DATA2, p_sfpu::LCONST_1, LREG_TMP, LREG_DATA2, 0);
            TTI_SFPADD(LREG_DATA3, p_sfpu::LCONST_1, p_sfpu::LREG7, LREG_DATA3, 0);
            TT_SFPSTORE(LREG_DATA0, mode, ADDR_MOD_7, output);
            TT_SFPSTORE(LREG_DATA1, mode, ADDR_MOD_7, output + 2);
            TT_SFPSTORE(LREG_DATA2, mode, ADDR_MOD_7, output + 16);
            TT_SFPSTORE(LREG_DATA3, mode, ADDR_MOD_7, output + 18);
        }
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <uint32_t tiles>
inline void cascade_rescale_add(uint32_t current) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, cascade_rescale_add, (tiles), 5, 4, current, VectorMode::None)));
}
}  // namespace ckernel
#endif

#if defined(CASCADE_QK_OVERLAP)
#include "attention_prefill_overlap.hpp"
namespace cascade_prefill {
#else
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
    for (uint32_t h = 0; h < heads; ++h) {
        reconfig_data_format(k, q);
        matmul_block_init<true>(q, k, true, 4, 1, 4);
        tile_regs_acquire();
        matmul_block_k<true>(q, k, h * 4, 0, 0, true, 4, 1, 4, 4, 4);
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
            binary_max_tile_init();
            binary_max_tile(4, 5, 4, VectorMode::C);
        }
        sfpu_bcast_col_init();
        ckernel::cascade_center_scale<scale>();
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
        pack_tile<true>(0, next + 1, h);
        PACK((llk_pack_reconfig_l1_acc(1)));
        for (uint32_t j = 1; j < 4; ++j) {
            pack_tile<true>(j, next + 1, h);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        PACK((llk_pack_relu_config(ReluConfig::none())));
        tile_regs_release();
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

#endif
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
        cb_wait_front(state + 1, heads);
        cb_wait_front(next + 1, heads);
    }
    cb_reserve_back(out, heads * 4);
    pack_reconfig_data_format(out);
    for (uint32_t h = 0; h < heads; ++h) {
        reconfig_data_format(v, scores);
        matmul_block_init<true>(scores, v, false, 4, 1, 4);
        tile_regs_acquire();
        matmul_block_k<true>(scores, v, h * 4, 0, 0, false, 4, 1, 4, 4, 4);
        if (!initial) {
            reconfig_data_format_srca(factor);
            copy_init(factor);
            copy_tile(factor, h, 4);
            for (uint32_t j = 0; j < 4; j += 2) {
                copy_tile(old, h * 4 + j, 5);
                copy_tile(old, h * 4 + j + 1, 6);
                sfpu_bcast_col_init();
#if (GQA_ADD_PROBE & 1)
                ckernel::cascade_rescale_add<2>(j);
#else
                sfpu_mul_bcast_col(5, 4);
                sfpu_mul_bcast_col(6, 4);
                add_binary_tile_init();
                add_binary_tile(5, j, j);
                add_binary_tile(6, j + 1, j + 1);
#endif
            }
            // Slots 5 and 6 retire after the last numerator update.
            copy_tile(state + 1, h, 5);
            copy_tile(next + 1, h, 6);
            sfpu_bcast_col_init();
#if (GQA_ADD_PROBE & 2)
            ckernel::cascade_rescale_add<1>(6);
#else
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
        if (!initial) {
            pack_tile(6, next + 1);
        }
        tile_regs_release();
    }
    cb_pop_front(v, 16);
    cb_pop_front(scores, heads * 4);
    cb_push_back(out, heads * 4);
    if (!initial) {
        cb_pop_front(old, heads * 4);
        cb_pop_front(state + 1, heads);
        cb_pop_front(factor, heads);
        cb_pop_front(next + 1, heads);
        cb_reserve_back(next + 1, heads);
        cb_push_back(next + 1, heads);
    }
}
}  // namespace cascade_prefill
