// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// QUERY_ROWS tile rows of one head: rotate q and k, scores = q @ k^T + mask and their peaks, weights = exp(scores -
// peaks) and their sums, output = weights @ v / sums.
//
// Compile-time args: 0 keys (tiles), 1 masked, 2 scale (FP32 bits). Runtime args: 0 first tile row.

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "attention_sfpu.hpp"

using namespace attention;

namespace {

constexpr uint32_t KEYS = get_compile_time_arg_val(0);
constexpr bool MASKED = get_compile_time_arg_val(1) != 0;
constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(2);
static_assert(KEYS % KEY_CHUNK == 0);

void copy_begin(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}

void sfpu_begin() { MATH((SFPU_UNARY_INIT(unused))); }

void rotate(uint32_t first) {
    cb_wait_front(CB_QK_IN, 2 * OWN);
    cb_wait_front(CB_ROPE, 2 * QUERY_ROWS * PAIRS);
    cb_reserve_back(CB_Q, OWN);
    cb_reserve_back(CB_K_OWN, HEAD_TILES * KEYS);
    for (uint32_t r = 0; r < QUERY_ROWS; ++r) {
        for (uint32_t t = 0; t < PAIRS; ++t) {
            const uint32_t q = r * HEAD_TILES + t, table = r * PAIRS + t;
            tile_regs_acquire();
            copy_begin(CB_QK_IN);
            copy_tile(CB_QK_IN, q, 0);
            copy_tile(CB_QK_IN, q + PAIRS, 1);
            copy_tile(CB_QK_IN, OWN + q, 2);
            copy_tile(CB_QK_IN, OWN + q + PAIRS, 3);
            copy_begin(CB_ROPE);
            copy_tile(CB_ROPE, table, DST_COS);
            copy_tile(CB_ROPE, QUERY_ROWS * PAIRS + table, DST_SIN);
            sfpu_begin();
            ATTENTION_SFPU(attention_rotate);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_Q);
            pack_tile<true>(0, CB_Q, q);
            pack_tile<true>(1, CB_Q, q + PAIRS);
            pack_reconfig_data_format(CB_K_OWN);
            pack_tile<true>(2, CB_K_OWN, k_tile(first + r, t));
            pack_tile<true>(3, CB_K_OWN, k_tile(first + r, t + PAIRS));
            tile_regs_release();
        }
    }
    cb_push_back(CB_Q, OWN);
    cb_push_back(CB_K_OWN, HEAD_TILES * KEYS);
}

void load_stats(uint32_t dst) {
    cb_wait_front(CB_STATS, 1);
    copy_tile(CB_STATS, 0, dst);
}

// Pack a chunk of scores or weights, and the statistics after it.
void pack_chunk(uint32_t cb, uint32_t key) {
    for (uint32_t r = 0; r < QUERY_ROWS; ++r) {
        for (uint32_t c = 0; c < KEY_CHUNK; ++c) {
            pack_tile<true>(r * KEY_CHUNK + c, cb, r * KEYS + key + c);
        }
    }
    cb_reserve_back(CB_STATS, 1);
    pack_tile<true>(DST_STATS, CB_STATS, 0);
    cb_push_back(CB_STATS, 1);
}

void score() {
    cb_wait_front(CB_Q, OWN);
    if constexpr (MASKED) {
        cb_wait_front(CB_MASK, KEYS / KEY_CHUNK);
    }
    cb_reserve_back(CB_SCORES, QUERY_ROWS * KEYS);
    pack_reconfig_data_format(CB_SCORES);
    for (uint32_t key = 0; key < KEYS; key += KEY_CHUNK) {
        const uint32_t k = k_tile(key, 0);
        cb_wait_front(CB_K, k + K_CHUNK_TILES);
        tile_regs_acquire();
        reconfig_data_format<SrcOrder::Reverse>(CB_Q, CB_K);
        matmul_block_init<true>(CB_Q, CB_K, /*transpose=*/1, KEY_CHUNK, QUERY_ROWS, HEAD_TILES);
        matmul_block_k<true>(CB_Q, CB_K, 0, k, 0, 1, KEY_CHUNK, QUERY_ROWS, HEAD_TILES, HEAD_TILES, KEY_CHUNK);
        if constexpr (MASKED) {
            copy_begin(CB_MASK);
            copy_tile(CB_MASK, key / KEY_CHUNK, DST_MASK);
        }
        if (key > 0) {
            copy_begin(CB_STATS);
            load_stats(DST_STATS);
            cb_pop_front(CB_STATS, 1);
        }
        sfpu_begin();
        if (key == 0) {
            ATTENTION_SFPU(attention_clear);
        }
        ATTENTION_SFPU_T(attention_peaks, 0, MASKED);
        ATTENTION_SFPU_T(attention_peaks, 1, MASKED);
        ATTENTION_SFPU_T(attention_peaks, 2, MASKED);
        if (key + KEY_CHUNK == KEYS) {
            ATTENTION_SFPU(attention_row_peaks);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_chunk(CB_SCORES, key);
        tile_regs_release();
    }
    cb_push_back(CB_SCORES, QUERY_ROWS * KEYS);
}

void exponentiate() {
    cb_wait_front(CB_SCORES, QUERY_ROWS * KEYS);
    cb_reserve_back(CB_WEIGHTS, QUERY_ROWS * KEYS);
    copy_begin(CB_SCORES);  // the statistics have the same format
    sfpu_begin();
    ATTENTION_SFPU_T(attention_constants, SCALE_BITS);
    for (uint32_t key = 0; key < KEYS; key += KEY_CHUNK) {
        tile_regs_acquire();
        for (uint32_t r = 0; r < QUERY_ROWS; ++r) {
            for (uint32_t c = 0; c < KEY_CHUNK; ++c) {
                copy_tile(CB_SCORES, r * KEYS + key + c, r * KEY_CHUNK + c);
            }
        }
        load_stats(DST_STATS);
        cb_pop_front(CB_STATS, 1);
        ATTENTION_SFPU_T(attention_weights, 0);
        ATTENTION_SFPU_T(attention_weights, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_chunk(CB_WEIGHTS, key);
        tile_regs_release();
    }
    cb_push_back(CB_WEIGHTS, QUERY_ROWS * KEYS);
}

template <uint32_t R>
void output() {
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(CB_WEIGHTS, CB_V);
    matmul_block_init<true>(CB_WEIGHTS, CB_V, /*transpose=*/0, HEAD_TILES, 1, 1);
    matmul_block_k<true>(CB_WEIGHTS, CB_V, R * KEYS, 0, 0, 0, HEAD_TILES, 1, 1, KEYS, HEAD_TILES);
    copy_begin(CB_STATS);
    load_stats(DST_OUT_STATS);
    sfpu_begin();
    ATTENTION_SFPU_T(attention_normalize, R);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_OUT, HEAD_TILES);
    for (uint32_t t = 0; t < HEAD_TILES; ++t) {
        pack_tile(t, CB_OUT);
    }
    cb_push_back(CB_OUT, HEAD_TILES);
    tile_regs_release();
}

}  // namespace

void kernel_main() {
    static_assert(QUERY_ROWS == 2 && KEY_CHUNK == 3 && DST_STATS < 8, "the tile layout of DST is written out");
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K, CB_Q);
    rotate(get_arg_val<uint32_t>(0));
    score();
    exponentiate();
    cb_wait_front(CB_WEIGHTS, QUERY_ROWS * KEYS);
    cb_wait_front(CB_V, KEYS * HEAD_TILES);
    pack_reconfig_data_format(CB_OUT);
    output<0>();
    output<1>();
}
