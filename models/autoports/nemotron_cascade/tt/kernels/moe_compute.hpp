// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_format.hpp"
#ifdef WIDE_EXPERT
#include "moe_precision.hpp"
#endif
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/relu.h"

template <uint32_t A, uint32_t B, uint32_t K, uint32_t block, bool gate = false>
inline void product(bool continuing = false, bool routed = false, uint32_t limit = K) {
    tile_regs_acquire();
#ifdef ROUTE_UNION
    // Restore the prefix sum before issuing more FMAs. Adding partial
    // products afterwards would make the reduction depend on the batch.
    if (continuing) {
        cb_wait_front(19, 1);
        reconfig_data_format_srca(19);
        copy_init(19);
        copy_tile(19, 0, 0);
        cb_pop_front(19, 1);
        reconfig_data_format<SrcOrder::Reverse>(A, B);
    }
#endif
    matmul_init(A, B);
    for (uint32_t k = 0; k < limit; k += block) {
#ifdef EARLY_SHARED
        uint32_t weight = K == 120 && k >= 90 ? 51 : B;
#if SHARED_IO >= 3
        if (K == 120 && k >= 105) {
            weight = 54;
        }
#endif
#ifdef DUAL_DOWN
        if (routed && K == 84 && k >= 48) {
            weight = 53;
        }
#if DUAL_DOWN > 0
        if (K == 120 && k >= 90 - DUAL_DOWN && k < 90) {
            weight = 54;
        }
#endif
#endif
#else
        constexpr uint32_t weight = B;
#endif
        cb_wait_front(weight, block);
        for (uint32_t j = 0; j < block; j++) {
            matmul_tiles(A, weight, k + j, j, 0);
#ifdef WIDE_EXPERT
            if constexpr (A == 2) {
                matmul_tiles(60, weight, k + j, j, 0);
            } else {
                static_assert(A == 5);
                matmul_tiles(expert_low_down, weight, k + j, j, 0);
            }
#elif defined(ROUTER_LO)
            if constexpr (gate) {
                matmul_tiles(60, weight, k + j, j, 0);
            }
#endif
        }
        cb_pop_front(weight, block);
    }
}

inline void router_score() {
#if defined(WIDE_EXPERT) && defined(GROUP_PROMPT)
    cb_wait_front(60, 90);
#elif defined(ROUTER_LO) && !defined(WIDE_EXPERT)
    cb_wait_front(60, 84);
#endif
#ifdef GATE_PLANES
    tile_regs_acquire();
    matmul_init(2, 3);
    for (uint32_t k = 0; k < 84; k += 6) {
#ifdef GATE_PREFETCH
        if (k % GATE_PREFETCH == 0) {
            cb_wait_front(2, k + GATE_PREFETCH);
            cb_wait_front(60, k + GATE_PREFETCH);
        }
#endif
        cb_wait_front(3, 12);
        for (uint32_t j = 0; j < 6; j++) {
            matmul_tiles(2, 3, k + j, 2 * j, 0);
            matmul_tiles(2, 3, k + j, 2 * j + 1, 0);
            matmul_tiles(60, 3, k + j, 2 * j, 0);
            matmul_tiles(60, 3, k + j, 2 * j + 1, 0);
        }
        cb_pop_front(3, 12);
    }
#elif defined(BATCH_ROUTER)
    tile_regs_acquire();
    matmul_init(2, 3);
    cb_wait_front(3, 84);
    for (uint32_t k = 0; k < 84; k++) {
        matmul_tiles(2, 3, k, k, 0);
#ifdef ROUTER_LO
        matmul_tiles(60, 3, k, k, 0);
#endif
    }
#else
    product<2, 3, 84, 4, true>();
#endif
#if defined(WIDE_EXPERT) && defined(GROUP_PROMPT)
    cb_pop_front(60, 90);
#elif defined(ROUTER_LO) && !defined(WIDE_EXPERT)
    cb_pop_front(60, 84);
#endif
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0xbf800000, active_rows);
    exp_tile_init();
    exp_tile<false, false, InputClamping::ClampToNegative, active_iterations>(0, active_rows);
    binop_with_scalar_tile_init();
    add_unary_tile(0, 0x3f800000, active_rows);
    recip_tile_init();
    recip_tile(0, active_rows);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(10, 1);
    pack_reconfig_data_format(10);
    pack_tile(0, 10);
    cb_push_back(10, 1);
    tile_regs_release();
    pack_reconfig_data_format(6);
}

inline void expert_math(uint32_t core) {
#ifdef GATE_PREFETCH
#ifdef ROUTE_UNION
    if (core >= 4)
#else
    if (core < 96)
#endif
#endif
    {
        cb_wait_front(2, 84);
#ifdef WIDE_EXPERT
        cb_wait_front(60, 84);
#endif
    }
    reconfig_data_format<SrcOrder::Reverse>(2, 3);
#ifdef EARLY_SHARED
    constexpr uint32_t up_width = 90;
    if (core < 30) {
#ifdef BFP8_UP
        reconfig_data_format<SrcOrder::Reverse>(2, expert_up);
#endif
        product<2, expert_up, 84, 4>();
        relu_tile_init();
        relu_tile(0);
        mul_binary_tile_init();
        row_mul(0, 0, 0);
#ifdef WIDE_EXPERT
        emit_pair<6>();
#else
        emit();
#endif
    }
    if (core >= 96) {
#else
    constexpr uint32_t up_width = union_width;
#ifdef UNION_SHARED
    if (core >= shared_worker && core < shared_worker + 30) {
#ifdef BFP8_UP
        reconfig_data_format<SrcOrder::Reverse>(2, expert_up);
#endif
        product<2, expert_up, 84, 4>();
        relu_tile_init();
        relu_tile(0);
        mul_binary_tile_init();
        row_mul(0, 0, 0);
#ifdef WIDE_EXPERT
        emit_pair<6>();
#else
        emit();
#endif
    }
#endif
    if (core < 4) {
#endif
        router_score();
    }
#ifdef ROUTE_UNION
    cb_wait_front(18, 1);
    const auto groups = read_tile_value(18, 0, 0);
#ifdef TRIM_UNION
    const auto tail_width = read_tile_value(18, 0, 1);
#endif
    cb_pop_front(18, 1);
#else
    constexpr uint32_t groups = BATCH_SIZE;
#endif
    for (uint32_t row = 0; row < groups; row++) {
#ifdef TRIM_UNION
        const uint32_t width = row + 1 == groups ? tail_width : up_width;
#else
        constexpr uint32_t width = up_width;
#endif
        for (uint32_t col = core; col < width; col += 100) {
#if defined(BFP8_UP) || defined(BFP8_DOWN)
            reconfig_data_format<SrcOrder::Reverse>(2, expert_up);
#endif
            product<2, expert_up, 84, 4>(false, true);
            relu_tile_init();
            relu_tile(0);
            mul_binary_tile_init();
            row_mul(0, 0, 0);
            cb_wait_front(13, 1);
#ifdef BFP8_UP
            reconfig_data_format_srca(13);
#endif
            copy_init(13);
            copy_tile(13, 0, 1);
#ifdef WIDE_EXPERT
            unpack_gate();
#endif
            sfpu_bcast_col_init();
            sfpu_mul_bcast_col(0, 1, active_rows);
            cb_pop_front(13, 1);
#ifdef WIDE_EXPERT
            emit_pair<6>();
#else
            emit();
#endif
        }
        if (core < 84) {
            cb_wait_front(5, union_width);
#if defined(BFP8_UP) || defined(BFP8_DOWN)
            reconfig_data_format<SrcOrder::Reverse>(5, 15);
#endif
#ifdef TRIM_UNION
            product<5, 15, union_width, 5>(row > 0, false, width);
#ifdef UNION_SHARED
            if (row + 1 == groups) {
                // Keep the very same accumulator. Slots 128,129 come
                // after every routed slice even when a wave is full.
                cb_wait_front(59, 30);
                cb_wait_front(51, 30);
                for (uint32_t j = 0; j < 30; ++j) {
                    matmul_tiles(59, 51, j, j, 0);
                }
                cb_pop_front(59, 30);
                cb_pop_front(51, 30);
            }
#endif
#else
            product<5, 15, union_width, 5>(row > 0);
#endif
#ifdef ROUTE_UNION
            if (row + 1 < groups) {
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(19);
                cb_reserve_back(19, 1);
                pack_tile(0, 19);
                cb_push_back(19, 1);
                tile_regs_release();
                pack_reconfig_data_format(6);
            } else {
                emit_partial();
            }
#else
            emit_partial();
#endif
            cb_pop_front(5, union_width);
        }
    }
#if !defined(ROUTE_UNION) && !defined(EARLY_SHARED)
    if (core < 84) {
        cb_wait_front(16, 1);
        tile_regs_acquire();
#ifdef BFP8_DOWN
        reconfig_data_format_srca(16);
#endif
        copy_init(16);
        copy_tile(16, 0, 0);
        emit();
        cb_pop_front(16, 1);
    }
#endif
    cb_pop_front(2, 84);
}
