// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

// route_decode, column `col`'s reducer (RISCV_0):
//   1. reads the bf16 bias row into cb_bias (num_cols 1x32 tiles) while the partial cores run;
//   2. once its num_parts partials have landed in cb_parts (sem_parts), publishes them to the compute;
//   3. takes the compute's bf16 [score, ranking] 1x32 tiles from cb_out and keeps the top_k of its 32 experts by
//      ranking, best first and of equal rankings the lower id first, as (order key, expert id, fp32 score) triplets --
//      the persistent MoE router's candidates (dataflow/router_reduce.cpp);
//   4. writes them into slot `col` of the merge core's cb_cand (the same address here) and bumps its sem_cand.
//
// Compile-time args: 0: cb_parts   1: num_parts   2: cb_bias   3: cb_out   4: cb_cand   5: top_k   6: num_cols
//   7: sem_parts   8: sem_cand   9+: TensorAccessorArgs(bias)
// Runtime args: 0: bias address   1: col   2: merge NoC x   3: merge NoC y

namespace {
// Monotonic in the fp32 value: bigger value <=> bigger key (the merge merges on these).
FORCE_INLINE uint32_t f32_order_key(uint32_t bits) { return (bits >> 31) ? ~bits : (bits | 0x80000000u); }
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_parts = get_compile_time_arg_val(0);
    constexpr uint32_t num_parts = get_compile_time_arg_val(1);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t cb_cand = get_compile_time_arg_val(4);
    constexpr uint32_t top_k = get_compile_time_arg_val(5);
    constexpr uint32_t num_cols = get_compile_time_arg_val(6);
    constexpr uint32_t sem_parts = get_compile_time_arg_val(7);
    constexpr uint32_t sem_cand = get_compile_time_arg_val(8);
    constexpr auto bias_args = TensorAccessorArgs<9>();
    constexpr uint32_t kRowTileBytes = 64;  // a 1x32 bf16 tile
    constexpr uint32_t slot_bytes = top_k * 3u * 4u;

    const auto bias = TensorAccessor(bias_args, get_arg_val<uint32_t>(0));
    const uint32_t col = get_arg_val<uint32_t>(1);
    const uint32_t merge_x = get_arg_val<uint32_t>(2);
    const uint32_t merge_y = get_arg_val<uint32_t>(3);

    cb_reserve_back(cb_bias, num_cols);
    noc_async_read(bias.get_noc_addr(0), get_write_ptr(cb_bias), num_cols * kRowTileBytes);
    noc_async_read_barrier();
    cb_push_back(cb_bias, num_cols);

    {
        DeviceZoneScopedN("ROUTE_PARTS_WAIT");
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_parts)), num_parts);
    }
    cb_reserve_back(cb_parts, num_parts);
    cb_push_back(cb_parts, num_parts);

    // cb_out: the score tile, then the ranking tile; a 1x32 tile is its 32 values in column order (faces 0 and 1).
    cb_wait_front(cb_out, 2);
    const uint32_t slot_l1 = get_write_ptr(cb_cand) + col * slot_bytes;
    {
        DeviceZoneScopedN("ROUTE_TOPK");
        // The ranking tile's 32 bf16 as 16 words (expert 2w in the low half), read once; the scores only for the
        // winners.
        invalidate_l1_cache();
        auto* l1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_out));
        // One pass keeping the best top_k sorted: an expert goes after every held one of an equal or bigger key, so
        // equal keys keep the lower expert first.
        uint32_t best_key[top_k];
        uint32_t best_at[top_k];
        uint32_t held = 0;
        for (uint32_t w = 0; w < 16u; ++w) {
            const uint32_t pair = l1[16u + w];
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t key = f32_order_key(h == 0u ? (pair << 16) : (pair & 0xFFFF0000u));
                if (held == top_k && key <= best_key[top_k - 1u]) {
                    continue;
                }
                uint32_t p = held < top_k ? held++ : top_k - 1u;
                while (p > 0u && best_key[p - 1u] < key) {
                    best_key[p] = best_key[p - 1u];
                    best_at[p] = best_at[p - 1u];
                    --p;
                }
                best_key[p] = key;
                best_at[p] = 2u * w + h;
            }
        }
        auto* cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1);
        for (uint32_t j = 0; j < top_k; ++j) {
            const uint32_t i = best_at[j];
            const uint32_t pair = l1[i >> 1];
            cand[3u * j] = best_key[j];
            cand[3u * j + 1u] = col * 32u + i;
            cand[3u * j + 2u] = (i & 1u) != 0u ? (pair & 0xFFFF0000u) : (pair << 16);
        }
    }
    cb_pop_front(cb_out, 2);
    noc_async_write(slot_l1, get_noc_addr(merge_x, merge_y, slot_l1), slot_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(merge_x, merge_y, get_semaphore(sem_cand)), 1);
    noc_async_atomic_barrier();
}
