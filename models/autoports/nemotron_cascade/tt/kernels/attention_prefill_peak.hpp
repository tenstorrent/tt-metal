// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_exp.hpp"
#include "attention_fixed.hpp"

#include "attention_max.hpp"

namespace cascade_prefill {
constexpr bool early_pv = heads == 4 || heads == 2;
constexpr uint32_t score_batch = (early_pv ? 2 : 4) * heads;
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
    cb_reserve_back(scores, score_batch);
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
                matmul_block_k<true>(q, k, (h + 1) * 4, 0, peak, true, 4, 1, 4, 4, 4);
            } else {
                constexpr uint32_t values = 6;
                cb_wait_front(values, 16);
                cb_wait_front(scores, score_batch);
                reconfig_data_format(values, scores);
                matmul_block_init<true>(scores, values, false, 4, 1, 4);
                matmul_block_k<true>(scores, values, 0, 0, 0, false, 4, 1, 4, 4, 4);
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
            // Retain the next QK product or the first PV product.
            // The latter occupies DST0..3 on exit from the final head.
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
    cb_push_back(scores, score_batch);
    cb_push_back(next, heads);
    cb_push_back(next + 1, heads);
}

// Only the first column of this tile contains scaled differences.
// Check for either signed zero on all rows, while PV is in flight.
// With no peak changes, the legacy polynomial evaluates to its
// constant term 0x3f800001. Transmit one uniform branch decision.
inline bool stationary(uint32_t factor, uint32_t h) {
    uint32_t same = 0;
#ifdef TRISC_UNPACK
    const auto addr = get_tile_l1_byte_address(get_operand_id(factor), h);
    auto values = reinterpret_cast<volatile uint32_t*>(addr);
    uint32_t difference = 0;
#pragma GCC unroll 16
    for (uint32_t row = 0; row < 16; ++row) {
        difference |= values[row * 16] | values[512 + row * 16];
    }
    same = (difference & 0x7fffffffu) == 0;
    mailbox_write(ckernel::ThreadId::MathThreadId, same);
    mailbox_write(ckernel::ThreadId::PackThreadId, same);
#endif
    MATH(same = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(same = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return same;
}

// All complete-page updates overwrite one fixed bank. The previous
// contents of each head have been loaded before any stores retire.
template <uint32_t scores, uint32_t v, uint32_t factor>
inline void output_page(uint32_t state, uint32_t next, bool initial, uint32_t out) {
    if (!early_pv) {
        cb_wait_front(v, 16);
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
    for (uint32_t h = 0; h < heads; ++h) {
        if (!early_pv || h) {
            reconfig_data_format(v, scores);
            matmul_block_init<true>(scores, v, false, 4, 1, 4);
            tile_regs_acquire();
            matmul_block_k<true>(scores, v, h * 4, 0, 0, false, 4, 1, 4, 4, 4);
        }
        if (!initial) {
            const bool unchanged = stationary(factor, h);
            reconfig_data_format_srca(factor);
            copy_init(factor);
            if (unchanged) {
                for (uint32_t j = 0; j < 4; ++j) {
                    copy_tile(out, h * 4 + j, 4 + j);
                }
                add_binary_tile_init();
                ckernel::cascade_fixed_add<4, 0, 4>();
                copy_tile(state + 1, h, 5);
                copy_tile(next + 1, h, 6);
                ckernel::cascade_fixed_add<5, 6, 1>();
            } else {
                copy_tile(factor, h, 4);
                exp_tile_init<false>();
                MATH((exp_tile_first_column<false, 0x3F80>(4)));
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
