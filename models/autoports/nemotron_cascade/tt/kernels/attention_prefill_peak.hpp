// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_exp.hpp"
#include "attention_fixed.hpp"

#include "attention_max.hpp"
#ifdef GQA_PV_PIPELINE
#include "attention_pv_pipeline.hpp"
#endif

namespace cascade_prefill {
#ifdef GQA_PAIRED_PV
constexpr bool early_pv = false;
#else
constexpr bool early_pv = heads == 4 || heads == 2;
#endif
constexpr uint32_t score_batch = (early_pv ? 2 : 4) * heads;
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
    cb_reserve_back(scores, score_batch);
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
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(peak, next);
        if (!initial) {
            pack_tile(prev, factor);
        }

        // Keep the current four QK tiles untouched. After PACK has
        // drained max and factor, free just the other half for MATH.
        if (early_pv || h + 1 < heads) {
            PACK(TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK));
            PACK(TT_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, peak / 4));
            PACK((_llk_packer_set_math_semaphore_<p_stall::NONE>()));
            tile_regs_acquire();

            if (h + 1 < heads) {
                reconfig_data_format(k, q);
                matmul_block_init<true>(q, k, true, 4, 1, 4);
                cascade_query::product<heads>(q, k, h + 1, peak);
            } else {
                constexpr uint32_t values = 6;
                cb_wait_front(values, cascade_query::value_tiles);
                cb_wait_front(scores, score_batch);
                reconfig_data_format(values, scores);
                matmul_block_init<true>(scores, values, false, 4, 1, 4);
                cascade_query::value_product(scores, values, 0, 0);
            }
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

        if (early_pv && h + 1 == heads / 2) {
            cb_push_back(scores, score_batch);
            cb_reserve_back(scores, score_batch);
        }
        pack_tile<true>(curr, next + 1, h);
        PACK((llk_pack_reconfig_l1_acc(1)));
        for (uint32_t j = 1; j < 4; ++j) {
            pack_tile<true>(curr + j, next + 1, h);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        PACK((llk_pack_relu_config(ReluConfig::none())));
        if (early_pv || h + 1 < heads) {
#ifdef CASCADE_UNITY
            // A second grouped PV accumulates in 4..7. The last head's
            // probabilities must be retired before reusing those slots.
            if (early_pv && h + 1 == heads) {
                PACK(TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK));
                PACK(TT_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, curr / 4));
            }
#endif
            // Retain the next QK product or the first PV product.
            // The latter occupies DST0..3 on exit from the final head.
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
    cb_push_back(scores, score_batch);
    cb_push_back(next, heads);
    cb_push_back(next + 1, heads);
}

// Check both signed zeros in the scaled differences. All threads
// consume the same decision. On the corrected path, all heads are
// checked together to permit a grouped PV when no row changed.
inline uint32_t stationary_mask(uint32_t factor, uint32_t first, uint32_t count) {
    uint32_t mask = 0;
#ifdef TRISC_UNPACK
    for (uint32_t h = first; h < first + count; ++h) {
        const auto addr = get_tile_l1_byte_address(get_operand_id(factor), h);
        auto values = reinterpret_cast<volatile uint32_t*>(addr);
        uint32_t difference = 0;
#pragma GCC unroll 16
        for (uint32_t row = 0; row < 16; ++row) {
            difference |= values[row * 16] | values[512 + row * 16];
        }
        mask |= static_cast<uint32_t>((difference & 0x7fffffffu) == 0) << h;
    }
    mailbox_write(ckernel::ThreadId::MathThreadId, mask);
    mailbox_write(ckernel::ThreadId::PackThreadId, mask);
#endif
    MATH(mask = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(mask = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return mask;
}

#ifdef CASCADE_UNITY
// Given the first PV in slots 0..3, issue the second in 4..7.
// Reuse the same MOP for the second pair. The prior numerator and
// all column sums receive one FP32 addition, with no scale changes.
template <uint32_t scores, uint32_t v>
inline void unchanged_group(uint32_t state, uint32_t next, uint32_t out) {
    for (uint32_t pair = 0; pair < heads / 2; ++pair) {
        if (pair) {
            tile_regs_acquire();
            cascade_query::value_product(scores, v, pair * 8, 0);
        }
        cascade_query::value_product(scores, v, pair * 8 + 4, 4);
        tile_regs_commit();
        tile_regs_wait();
        if (!pair) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        for (uint32_t j = 0; j < 8; ++j) {
            pack_tile(j, out);
        }
        tile_regs_release();
    }
    reconfig_data_format_srca(state + 1);
    copy_init(state + 1);
    tile_regs_acquire();
    for (uint32_t h = 0; h < heads; ++h) {
        copy_tile(state + 1, h, h);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t h = 0; h < heads; ++h) {
        pack_tile(h, next + 1);
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    tile_regs_release();
}

#endif

// All complete-page updates overwrite one fixed bank. The previous
// contents of each head have been loaded before any stores retire.
template <uint32_t scores, uint32_t v, uint32_t factor>
inline void output_page(uint32_t state, uint32_t next, bool initial, uint32_t out) {
    if (!early_pv) {
        cb_wait_front(v, cascade_query::value_tiles);
    }
    cb_wait_front(scores, heads * 4);
    if (!initial) {
        cb_wait_front(factor, heads);
        cb_wait_front(out, heads * 4);
        cb_wait_front(state + 1, heads);
        cb_wait_front(next + 1, heads);
    } else {
        cb_reserve_back(out, heads * 4);
    }
    pack_reconfig_data_format(out);
    uint32_t unchanged = 0;
    for (uint32_t h = 0; h < heads; ++h) {
#ifdef GQA_PV_PIPELINE
        pipelined_output<scores, v>(h, out);
#elif defined(GQA_PAIRED_PV)
        cascade_query::paired_value(scores, v, h, out);
#else
        if (!early_pv || h) {
            reconfig_data_format(v, scores);
            matmul_block_init<true>(scores, v, false, 4, 1, 4);
            tile_regs_acquire();
            cascade_query::value_product(scores, v, h * 4, 0);
        }
#endif
        if (!initial) {
#ifdef CASCADE_UNITY
            if (!h) {
                unchanged = stationary_mask(factor, 0, heads);
                if (unchanged == ((1u << heads) - 1)) {
                    unchanged_group<scores, v>(state, next, out);
                    break;
                }
            }
#else
            unchanged = stationary_mask(factor, h, 1);
#endif
            reconfig_data_format_srca(factor);
            copy_init(factor);
            if ((unchanged >> h) & 1) {
#ifdef CASCADE_UNITY
                copy_tile(state + 1, h, 6);
#else
                for (uint32_t j = 0; j < 4; ++j) {
                    copy_tile(out, h * 4 + j, 4 + j);
                }
                add_binary_tile_init();
                ckernel::cascade_fixed_add<4, 0, 4>();
                copy_tile(state + 1, h, 5);
                copy_tile(next + 1, h, 6);
                ckernel::cascade_fixed_add<5, 6, 1>();
#endif
            } else {
                copy_tile(factor, h, 4);
#ifdef CASCADE_UNITY
                cascade_exp_column<8>(4);
#else
                exp_tile_init<false>();
                MATH((exp_tile_first_column<false, 0x3F80>(4)));
#endif
                for (uint32_t j = 0; j < 4; j += 2) {
                    copy_tile(out, h * 4 + j, 5);
                    copy_tile(out, h * 4 + j + 1, 6);
                    sfpu_bcast_col_init();
                    ckernel::cascade_rescale_add<2>(j);
                }
                copy_tile(state + 1, h, 5);
                copy_tile(next + 1, h, 6);
                sfpu_bcast_col_init();
                ckernel::cascade_rescale_add<1>(6);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
#ifdef CASCADE_UNITY
        if ((unchanged >> h) & 1) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
#endif
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, out);
        }
        if (!initial) {
            pack_tile(6, next + 1);
        }
#ifdef CASCADE_UNITY
        if ((unchanged >> h) & 1) {
            PACK((llk_pack_reconfig_l1_acc(0)));
        }
#endif
        tile_regs_release();
    }
    cb_pop_front(v, cascade_query::value_tiles);
    cb_pop_front(scores, heads * 4);
    if (!initial) {
        cb_pop_front(out, heads * 4);
        cb_reserve_back(out, heads * 4);
        cb_pop_front(state + 1, heads);
        cb_pop_front(factor, heads);
        cb_pop_front(next + 1, heads);
        cb_reserve_back(next + 1, heads);
        cb_push_back(next + 1, heads);
    }
    cb_push_back(out, heads * 4);
}
}  // namespace cascade_prefill
