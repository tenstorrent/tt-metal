// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This core's q and k, the rotation of their positions and the mask; then the exchange of the rotated k.
//
// Compile-time args: 0 keys (tiles), 1 cores per head, 2 heads, 3 masked, 4.. accessors of qkv, cos, sin, mask.
// Common runtime args: 0-3 their addresses. Runtime args: 0 head, 1 first tile row, 2.. see Head.

#include "api/dataflow/dataflow_api.h"
#include "layout.hpp"
#include "share.hpp"

void kernel_main() {
    using namespace attention;
    constexpr uint32_t KEYS = get_compile_time_arg_val(0);
    constexpr uint32_t CORES = get_compile_time_arg_val(1);
    constexpr uint32_t WIDTH = get_compile_time_arg_val(2) * HEAD_TILES;  // of q, k or v, all heads
    constexpr bool MASKED = get_compile_time_arg_val(3) != 0;
    constexpr auto qkv_args = TensorAccessorArgs<4>();
    constexpr auto cos_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const auto qkv = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0));
    const auto cos = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(1));
    const auto sin = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(2));
    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);

    // The tables come from DRAM, so they are asked for first.
    cb_reserve_back(CB_ROPE, 2 * QUERY_ROWS * PAIRS);
    uint32_t l1 = get_write_ptr(CB_ROPE);
    for (uint32_t r = 0; r < QUERY_ROWS; ++r) {
        for (uint32_t t = 0; t < PAIRS; ++t) {
            const uint32_t page = (first + r) * HEAD_TILES + t;
            noc_async_read(cos.get_noc_addr(page), l1, FP32_TILE);
            noc_async_read(sin.get_noc_addr(page), l1 + QUERY_ROWS * PAIRS * FP32_TILE, FP32_TILE);
            l1 += FP32_TILE;
        }
    }
    constexpr uint32_t MASK_TILES = KEYS / KEY_CHUNK;
    if constexpr (MASKED) {
        // This branch is compiled without a mask too, when there are no args for it: any others do.
        constexpr auto mask_args = TensorAccessorArgs<MASKED ? sin_args.next_compile_time_args_offset() : 4>();
        const auto mask = TensorAccessor(mask_args, get_common_arg_val<uint32_t>(3));
        // Every line of the mask is the same. Lines 4c to 4c + 3 of a tile here are those of tile column c of its chunk.
        // Cores read different tile rows, not to crowd at the same pages.
        constexpr uint32_t FOUR_LINES = 4 * 16 * 2, FACE = 16 * 16 * 2;
        const uint32_t row = (first + 3 * head) % KEYS;
        cb_reserve_back(CB_MASK, MASK_TILES);
        l1 = get_write_ptr(CB_MASK);
        for (uint32_t key = 0; key < KEYS; ++key) {
            const uint64_t page = mask.get_noc_addr(row * KEYS + key);
            const uint32_t to = l1 + key / KEY_CHUNK * BF16_TILE + key % KEY_CHUNK * FOUR_LINES;
            noc_async_read(page, to, FOUR_LINES);
            noc_async_read(page + FACE, to + FACE, FOUR_LINES);
        }
    }
    cb_reserve_back(CB_QK_IN, 2 * OWN);
    l1 = get_write_ptr(CB_QK_IN);
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t r = 0; r < QUERY_ROWS; ++r) {
            const uint32_t page = (first + r) * 3 * WIDTH + part * WIDTH + head * HEAD_TILES;
            for (uint32_t t = 0; t < HEAD_TILES; ++t) {
                noc_async_read(qkv.get_noc_addr(page + t), l1, BF16_TILE);
                l1 += BF16_TILE;
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_ROPE, 2 * QUERY_ROWS * PAIRS);
    cb_push_back(CB_QK_IN, 2 * OWN);
    if constexpr (MASKED) {
        cb_push_back(CB_MASK, MASK_TILES);
    }

    cb_reserve_back(CB_K, HEAD_TILES * KEYS);
    cb_wait_front(CB_K_OWN, HEAD_TILES * KEYS);
    const Head group(2, CORES, K_ARRIVED, K_READY);
    const uint32_t k = get_write_ptr(CB_K);
    for (uint32_t r = 0; r < QUERY_ROWS; ++r) {
        for (uint32_t t = 0; t < HEAD_TILES; ++t) {
            group.give(k + k_tile(first + r, t) * BF16_TILE, BF16_TILE);
        }
    }
    group.collect();
    for (uint32_t chunk = 0; chunk < KEYS / KEY_CHUNK; ++chunk) {
        group.spread(chunk, k + chunk * K_CHUNK_TILES * BF16_TILE, K_CHUNK_TILES * BF16_TILE);
        cb_push_back(CB_K, K_CHUNK_TILES);
    }
    noc_async_write_barrier();
}
