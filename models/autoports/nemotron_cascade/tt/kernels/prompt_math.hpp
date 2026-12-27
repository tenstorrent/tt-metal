// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifndef DENSE_PLANES
#define DENSE_PLANES 1
#endif
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "attention_split.hpp"
#ifdef POST
#include "collective_compute.hpp"

inline void post_group_sum(uint32_t core) {
    for (uint32_t row = 0; row < 4; ++row) {
#if TP_OWNER
        if (row != get_arg_val<uint32_t>(13)) {
            cb_wait_front(35, 1);
            cb_pop_front(35, 1);
            continue;
        }
#endif
        collective_sum(core);
    }
}
#else
#include "fixed_row_sum.hpp"
#endif

template <uint32_t cb, uint32_t n = 1>
inline void emit() {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb, n);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, cb);
    }
    cb_push_back(cb, n);
    tile_regs_release();
}

template <uint32_t ktiles>
inline void project_columns(uint32_t core) {
#ifdef PARTIAL_ONLY
    cb_wait_front(2, 4);
    tile_regs_acquire();
    reconfig_data_format_srca(2);
    copy_init(2);
    for (uint32_t i = 0; i < 4; ++i) {
        copy_tile(2, i, i);
    }
    emit<6, 4>();
    cb_pop_front(2, 4);
#else
#if !(PROMPT_PHASE & 4) || defined(UNICAST_INPUT) || defined(SPLIT_PROMPT)
    cb_wait_front(3, DENSE_PLANES * ktiles);
#endif
    reconfig_data_format<SrcOrder::Reverse>(2, 3);
    matmul_init(2, 3);
#ifdef SPLIT_PROMPT
    constexpr uint32_t depth = ktiles == 84 ? 14 : 16;
    tile_regs_acquire();
    for (uint32_t k0 = 0; k0 < ktiles; k0 += depth) {
        cb_wait_front(2, depth * 8);
        for (uint32_t k = 0; k < depth; ++k) {
            for (uint32_t row = 0; row < 4; ++row) {
                const uint32_t a = 8 * k + 2 * row;
                const uint32_t w = DENSE_PLANES * (k0 + k);
                matmul_tiles(2, 3, a, w, row);
#if DENSE_PLANES == 2
                matmul_tiles(2, 3, a, w + 1, row);
#endif
                matmul_tiles(2, 3, a + 1, w, row);
#if DENSE_PLANES == 2
                matmul_tiles(2, 3, a + 1, w + 1, row);
#endif
            }
        }
        cb_pop_front(2, depth * 8);
    }
#ifdef SPLIT_QUERY
    if (core < cascade_query::low_columns) {
        emit_query<4>();
    } else
#endif
    {
        emit<6, 4>();
    }
#elif defined(POST_GRANULE)
    static_assert(ktiles == 32 && GROUPS == 1);
    // CB2 contains every K slice of all four rows. Keep that window
    // until the last row retires. The TP sender can start on row zero.
    cb_wait_front(2, 128);
    for (uint32_t first = 0; first < 4; first += POST_GRANULE) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < ktiles; ++k) {
            for (uint32_t r = 0; r < POST_GRANULE; ++r) {
                matmul_tiles(2, 3, 4 * k + first + r, k, r);
            }
        }
        emit<6, POST_GRANULE>();
    }
    cb_pop_front(2, 128);
#else
    tile_regs_acquire();
#ifdef UNICAST_INPUT
    for (uint32_t r = 0; r < 4; ++r) {
        cb_wait_front(2, ktiles);
        for (uint32_t k = 0; k < ktiles; ++k) {
            matmul_tiles(2, 3, k, k, r);
        }
        cb_pop_front(2, ktiles);
    }
#else
#ifdef PROMPT_SPAN
    static_assert(ktiles == 84);
    constexpr uint32_t depth = PROMPT_SPAN;
#else
    constexpr uint32_t depth = ktiles == 84 ? 21 : 32;
#endif
    // K-major activations. Four output tiles accumulate concurrently,
    // sharing the weights read from DRAM by this output-column worker.
    for (uint32_t k0 = 0; k0 < ktiles; k0 += depth) {
#if PROMPT_PHASE & 4
        cb_wait_front(3, k0 + depth);
#endif
        cb_wait_front(2, depth * 4);
        for (uint32_t k = 0; k < depth; ++k) {
            for (uint32_t r = 0; r < 4; ++r) {
                matmul_tiles(2, 3, k * 4 + r, k0 + k, r);
            }
        }
        cb_pop_front(2, depth * 4);
    }
#endif
    emit<6, 4>();
#endif
#endif
#if defined(POST) && !defined(PIPE_POST)
    post_group_sum(core);
#endif
}
