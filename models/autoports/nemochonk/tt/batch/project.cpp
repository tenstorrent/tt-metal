// SPDX-License-Identifier: Apache-2.0
// Use two groups of eight or one group of sixteen. The weight stream is
// shared between groups. Accumulate independently in DST until K is complete.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#ifdef NEMO_GDP_TP_ROWS
#include "../kernels/ffn_tp.hpp"
#endif
#ifdef NEMO_STRIPE_UNPACK
#include "api/compute/experimental/custom_mm.h"
#endif

#ifdef NEMO_GDP_HALF
#include "../gdp/half_math.hpp"
#endif

void kernel_main() {
    [[maybe_unused]] constexpr auto up = get_compile_time_arg_val(0);
    constexpr auto down = get_compile_time_arg_val(1);
    constexpr auto dk = get_compile_time_arg_val(2);
    constexpr auto chunk = get_compile_time_arg_val(3);
    constexpr auto groups = get_compile_time_arg_val(4);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
#ifdef NEMO_GDP_HALF
    half_pack(16);
#endif
#if !defined(NEMO_BFP_UP) && !defined(NEMO_GROUPED_UNPACK)
    matmul_init(0, 1);
#endif
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t x = pass ? 2 : 0;
        const uint32_t y = pass ? 17 : 16;
#ifdef NEMO_GDP_HALF
        if (pass) {
            pack_reconfig_data_format(17);
        }
#endif
#if defined(NEMO_SPLIT_VALUE) || defined(NEMO_REBALANCE)
        if (pass && !get_arg_val<uint32_t>(2)) {
            break;
        }
        const uint32_t cols = pass ? down : get_arg_val<uint32_t>(1);
#else
        const uint32_t cols = pass ? down : up;
#endif
        const uint32_t kt = pass ? dk : 96;
#ifdef NEMO_BFP_UP
#ifdef NEMO_PROTECT_V
#ifdef NEMO_BATCH_RING
        const uint32_t weight = pass ? NEMO_BATCH_RING : (get_arg_val<uint32_t>(0) ? 19 : 1);
#else
        const uint32_t weight = pass || get_arg_val<uint32_t>(0) ? 19 : 1;
#endif
#else
        const uint32_t weight = pass ? 19 : 1;
#endif
        reconfig_data_format<SrcOrder::Reverse>(x, weight);
        matmul_init(x, weight);
#ifdef NEMO_STRIPE_UNPACK
        static_assert(groups == 2 && chunk == 12 && dk == 12);
        // Only the unpacker changes. The standard math MOP still runs
        // all HiFi4 phases for each pair of source tiles.
        UNPACK((llk_unpack_AB_custom_mm_init<false>(x, weight)));
#endif
#else
#ifdef NEMO_DSA_LOCAL_W2
        // Both projections retain the same BF16 tile format.
        static_assert(groups == 1 && up == 3 && down == 4 && dk == 32 && chunk == 32);
        const uint32_t weight = pass ? 19 : 1;
#else
        constexpr uint32_t weight = 1;
#if defined(NEMO_GDP_WIDE_GATE) || defined(NEMO_GDP_INPUT)
        // Full BF16 W1 uses the same weight CB for W2. Either activation
        // can be FP32, independently of the weight format.
        if (pass) {
            reconfig_data_format<SrcOrder::Reverse>(x, weight);
            matmul_init(x, weight);
        }
#endif
#endif
#ifdef NEMO_STRIPE_UNPACK
        static_assert((groups == 1 || groups == 2) && chunk == 32 && dk == 32);
        UNPACK((llk_unpack_AB_custom_mm_init<false>(x, weight)));
#endif
#endif
#ifdef NEMO_GROUPED_UNPACK
        static_assert(groups == 2);
        matmul_block_init(x, weight, 0, 1, groups, kt);
#endif
#if defined(NEMO_PREFIX_TILES) && NEMO_PREFIX_TILES
        if (pass)
#endif
        {
            cb_wait_front(x, kt * groups);
        }
#ifndef NEMO_FLUSH_COLS
        cb_reserve_back(y, cols * groups);
#endif
        for (uint32_t c = 0; c < cols; ++c) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < kt; i += chunk) {
#if defined(NEMO_PREFIX_TILES) && NEMO_PREFIX_TILES
                if (!pass && !c) {
                    cb_wait_front(x, (i + chunk) * groups);
                }
#endif
                cb_wait_front(weight, chunk);
#ifdef NEMO_GROUPED_UNPACK
                // The same 32x32 tile feeds both 8x32 groups. A single
                // column per K step keeps both destinations in order.
                matmul_block_k(x, weight, i, 0, 0, 0, 1, groups, kt, chunk, 1);
#else
                for (uint32_t g = 0; g < groups; ++g) {
#ifdef NEMO_STRIPE_UNPACK
                    // Each group owns a contiguous K range. The weight CB
                    // advances only after both groups consume the stripe.
                    UNPACK((llk_unpack_AB_custom_mm(x, weight, g * kt + i, 0, chunk)));
                    MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(g, 1, 1, chunk)));
#else
                    for (uint32_t k = 0; k < chunk; ++k) {
#ifdef NEMO_PREFIX_TILES
                        static_assert(chunk == 12 && dk == chunk && groups == 2);
                        // W1 contains both 8-row groups per K chunk.
                        // W2 is a single K chunk, identical under either layout.
                        matmul_tiles(x, weight, i * groups + g * chunk + k, k, g);
#else
                        matmul_tiles(x, weight, g * kt + i + k, k, g);
#endif
                    }
#endif
                }
#endif
                cb_pop_front(weight, chunk);
            }
#ifdef NEMO_GDP_TP_ROWS
            // Only the Wo sum goes over TP. Six local RMS-normalized
            // heads bound every rank output by 288 on this checkpoint.
            constexpr uint32_t rows = NEMO_GDP_TP_ROWS;
            static_assert(dk == 12 && rows && rows <= 16 && (rows & (rows - 1)) == 0);
            if (pass) {
                for (uint32_t g = 0; g < groups; ++g) {
                    // Two vectors per four rows of each upper face.
                    ffn_tp::send<(rows < 4 ? 2 : rows / 2)>(g);
                }
            }
#endif
#if NEMO_GDP_HALF == 3
            if (!pass) {
                nearest_history(groups);
            }
#endif
            tile_regs_commit();
#ifdef NEMO_FLUSH_COLS
            cb_reserve_back(y, groups);
#endif
            tile_regs_wait();
            for (uint32_t g = 0; g < groups; ++g) {
                pack_tile(g, y);
            }
            tile_regs_release();
#ifdef NEMO_FLUSH_COLS
            cb_push_back(y, groups);
#endif
        }
#ifndef NEMO_FLUSH_COLS
        cb_push_back(y, cols * groups);
#endif
        cb_pop_front(x, kt * groups);
    }
}
