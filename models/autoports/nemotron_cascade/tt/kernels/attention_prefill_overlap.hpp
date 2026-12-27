// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_exp.hpp"

#include "attention_max.hpp"

namespace cascade_prefill {
// A complete page has no future keys. Retain its 32 x 128 QK
// product in FP32 DEST through the maximum and exponential. Only
// the probabilities that feed P @ V are materialized in L1.
template <uint32_t q, uint32_t k, uint32_t scores, uint32_t factor, uint32_t scale>
inline void score_page(uint32_t state, uint32_t next, bool initial) {
    cb_wait_front(k, cascade_query::key_tiles);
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
    cascade_query::product<heads>(q, k, 0, 0);
    for (uint32_t h = 0; h < heads; ++h) {
        const uint32_t curr = (h & 1) * 4;
        const uint32_t peak = 4 - curr;
        const uint32_t prev = peak + 1;
        if (!initial) {
            reconfig_data_format_srca(state);
            copy_init(state);
            copy_tile(state, h, prev);
        }
        binary_max_tile_init();
        ckernel::cascade_page_max<scale>(curr, peak, initial);
        if (!initial) {
            sub_binary_tile_init();
            sub_binary_tile(prev, peak, prev, VectorMode::C);
            binop_with_scalar_tile_init();
            mul_unary_tile(prev, scale, VectorMode::C);
#ifdef CASCADE_UNITY
            cascade_exp_column<8>(prev);
#else
            exp_tile_init<false>();
            MATH((exp_tile_first_column<false, 0x3F80>(prev)));
#endif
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
            cascade_query::product<heads>(q, k, h + 1, peak);
            tile_regs_commit();
        }
        // PACK only uses the opposite half. Keep full-precision
        // exponentials and the existing L1 denominator accumulation.
        exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, true>();
        PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, pack_exp_four, curr, VectorMode::None)));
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
    cb_pop_front(k, cascade_query::key_tiles);
    if (!initial) {
        cb_pop_front(state, heads);
        cb_push_back(factor, heads);
    }
    cb_push_back(scores, heads * 4);
    cb_push_back(next, heads);
    cb_push_back(next + 1, heads);
}

}  // namespace cascade_prefill
