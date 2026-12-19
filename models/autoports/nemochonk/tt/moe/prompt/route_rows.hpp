// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "route_slice.hpp"
#ifdef MOE_PAYLOAD
#include "projection_reader.hpp"
#include "../topk.hpp"
#ifdef NEMO_SELECTED_PANEL
#include "lane_plan.hpp"
#endif
#include "events.hpp"

#ifdef NEMO_BATCH_KEYS
inline void select_blocks(uint32_t buffer) {
    static_assert(NEMO_BATCH_KEYS == 4 && NEMO_RANK_MODE == 4 && (NEMO_MOE_SCHEDULE & (1 << 21)));
    invalidate_l1_cache();
    auto offsets = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buffer);
    auto scores = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 2048);
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 4096);
    BestTen list;
    for (uint32_t first = 0; first < 512; first += 4) {
        // Keep independent score and bias loads in flight. A block
        // below the incoming threshold cannot change the top ten.
        uint32_t raw[4];
        int32_t key[4];
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            raw[j] = scores[first + j];
            key[j] = offsets[first + j];
        }
        bool any = false;
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            key[j] += static_cast<int32_t>(fixed(raw[j]));
            any |= key[j] > list.best[9];
        }
        if (any) {
            // Recheck the current threshold in ascending ID order.
#pragma GCC unroll 1
            for (uint32_t j = 0; j < 4; ++j) {
                list.insert(first + j, key[j]);
            }
        }
    }
    uint32_t sum = 0;
    uint32_t weight[10];
    for (uint32_t j = 0; j < 10; ++j) {
        ids[j] = list.top[j];
        weight[j] = fixed(scores[list.top[j]]);
        sum += weight[j];
    }
    const ExpertQuotient divider(sum);
    for (uint32_t j = 0; j < 10; ++j) {
        ids[16 + j] = probability(weight[j], sum, &divider);
    }
    asm volatile("fence" ::: "memory");
}
#endif

template <uint32_t base_arg = 11>
void route_rows() {
    constexpr auto a = TensorAccessorArgs<5>();
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    const uint32_t first = get_arg_val<uint32_t>(base_arg + 0);
    const uint32_t planner = get_arg_val<uint32_t>(base_arg + 1);
    auto bias = TensorAccessor(a, get_arg_val<uint32_t>(base_arg + 2), 2048);
    auto scores = TensorAccessor(a, get_arg_val<uint32_t>(base_arg + 3), 2048);
    auto selected = TensorAccessor(a, get_arg_val<uint32_t>(base_arg + 4), 128);
#ifdef NEMO_ROUTE_HELPER
    // CB21 holds three 2048-byte pages. The TP writer uses
    // neither the old serial selector nor the expert-sum scratch.
    static_assert(rows == 4096 && base_arg == 0 && NEMO_ROUTE_TEAM && NEMO_GATE_PANELS);
    const uint32_t scratch = get_write_ptr(21);
#else
    const uint32_t scratch = get_write_ptr(22);
#endif
    noc_async_read(bias.get_noc_addr(0), scratch, 2048);
    auto record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 4096);
    for (uint32_t i = 0; i < 32; ++i) {
        record[i] = 0;
    }
    noc_async_read_barrier();
#ifndef NEMO_GATE_PANELS
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), 16);
#endif
#ifdef NEMO_STREAM_PLAN
    constexpr uint32_t chunk = route_slice::release;
#ifdef NEMO_ROUTE_TEAM
    constexpr uint32_t stride = route_slice::selectors;
#else
    constexpr uint32_t stride = 56;
#endif
#ifdef NEMO_SHORT_ROUTE
    static_assert(rows == 128 && chunk == 56);
    constexpr uint32_t primary = NEMO_SHORT_ROUTE == 1 ? 112 : 56;
    for (uint32_t base = 0; base < primary; base += chunk) {
#else
    for (uint32_t base = 0; base < rows; base += chunk) {
#endif
#ifdef NEMO_GATE_PANELS
        static_assert(rows <= route_slice::rows * 4 * route_slice::slots);
        static_assert(rows <= chunk * 4 * route_slice::slots && chunk % stride == 0);
        const uint32_t p = base / chunk;
#ifdef NEMO_ROUTE_HELPER
        constexpr uint32_t gate = 12;
#else
        constexpr uint32_t gate = 4;
#endif
        auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(gate + p / route_slice::slots));
        noc_semaphore_wait_min(flag, 16u * route_slice::prefix(p));
#endif
        const uint32_t end = base + chunk < rows ? base + chunk : rows;
        for (uint32_t row = base + first; row < end; row += stride) {
#else
    for (uint32_t row = first; row < rows; row += 56) {
#endif
#ifdef NEMO_SCORE_L1
            // The selector mirrors its immutable row for the diagnostic comparison.
            noc_async_write(scratch + 2048, scores.get_noc_addr(row), 2048);
#else
        noc_async_read(scores.get_noc_addr(row), scratch + 2048, 2048);
#endif
            noc_async_read_barrier();
#ifdef NEMO_BATCH_KEYS
            select_blocks(scratch);
#else
            select_experts(scratch);
#endif
            noc_async_write(scratch + 4096, selected.get_noc_addr(row), 128);
#ifdef NEMO_ROUTE_L1
            route_slice::deliver(planner, row, scratch + 4096);
#elif defined(NEMO_SELECTED_PANEL)
            static_assert(rows == 4096 && NEMO_LANE_PLAN == 3 && chunk == 224);
            static_assert(lane_plan::lanes == 3 && 2 * lane_plan::words == 40384);
            // Only the 10 IDs are needed by the planner. Keep the DRAM
            // record for the downstream mixture. The existing barrier
            // precedes every count, including the final partial batch.
            const auto dst = get_write_ptr(20) + 2 * lane_plan::lanes * lane_plan::words + row * 128;
            noc_async_write_one_packet(scratch + 4096, get_noc_addr(planner >> 16, planner & 65535, dst), 64);
#endif
            noc_async_write_barrier();
        }
#ifdef NEMO_STREAM_PLAN
#if NEMO_SCORE_L1 == 2
        const uint32_t batch = first / 32;
#else
        const uint32_t batch = base / chunk;
#endif
#ifdef NEMO_ROUTE_TEAM
        // All selectors acknowledge even an empty residue in the tail.
        noc_semaphore_inc(
            get_noc_addr(planner >> 16, planner & 65535, get_semaphore(route_slice::ready_word(batch))),
            route_slice::ready_bit(batch));
#else
        noc_semaphore_inc(
            get_noc_addr(planner >> 16, planner & 65535, get_semaphore(8 + batch / route_slice::slots)),
            1u << route_slice::shift(batch));
#endif
    }
#else
    noc_semaphore_inc(get_noc_addr(planner >> 16, planner & 65535, get_semaphore(4)), 1);
#endif
    noc_async_atomic_barrier();
}
#endif
