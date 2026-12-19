// SPDX-License-Identifier: Apache-2.0
// Build a compact list of tiles. Each tile holds at most MOE_GROUP destinations
// (token * 10 + route within token) for one of the 512 experts.
#include "api/dataflow/dataflow_api.h"
#include "route_slice.hpp"
#include "sum_panels.hpp"
#ifdef NEMO_LANE_PLAN
#include "lane_plan.hpp"
#endif
#ifdef NEMO_SLOT_REUSE
#include "slot_order.hpp"
#endif
#include "events.hpp"
#ifndef NEMO_PLANNER
#define NEMO_PLANNER 0
#endif
#ifndef NEMO_PLAN_WORKERS
#define NEMO_PLAN_WORKERS 56
#endif

void kernel_main() {
    events::stamp(0);
    constexpr uint32_t rows = get_compile_time_arg_val(0);
#ifndef NEMO_STREAM_PLAN
    constexpr uint32_t helpers = get_compile_time_arg_val(1);
    if constexpr (helpers) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), helpers);
    }
#if MOE_GROUP > 8
    // No ready count may arrive before all column counters are cleared.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), NEMO_PLAN_WORKERS);
#endif
    events::stamp(1);
#endif
#if defined(NEMO_MOE_LARGE) || defined(NEMO_SHORT_LIST)
    constexpr uint32_t stride = 34;
#ifdef NEMO_WIDE_PLAN
    static_assert(MOE_GROUP == 32 && rows == 8192 && NEMO_PLANNER == 4);
#else
    static_assert(MOE_GROUP == 32 && rows <= 4096);
#endif
#else
    constexpr uint32_t stride = ((MOE_GROUP + 17) / 16) * 16;
#endif
#if !defined(NEMO_ROUTE_L1) && !defined(NEMO_SELECTED_PANEL)
    constexpr auto a = TensorAccessorArgs<2>();
    const auto ids = TensorAccessor(a, get_arg_val<uint32_t>(0), 128);
#endif
    const uint32_t dst = get_write_ptr(20);
#ifdef NEMO_SELECTED_PANEL
    static_assert(rows == 4096 && NEMO_PLAN_WORKERS == 56 && NEMO_LANE_PLAN == 3 && NEMO_PLANNER == 4);
    static_assert(lane_plan::lanes == 3 && 2 * lane_plan::words == 40384);
    const uint32_t tmp = dst + 2 * lane_plan::lanes * lane_plan::words;
#else
    const uint32_t tmp = get_write_ptr(22);
#endif
#ifdef NEMO_WIDE_PLAN
    constexpr uint32_t scratch_rows = route_slice::rows;
#else
    constexpr uint32_t scratch_rows = rows;
#endif
#ifdef NEMO_ROUTE_L1
    static_assert(rows == 128 && scratch_rows == rows && NEMO_PLAN_WORKERS == 56 && NEMO_SHORT_ROUTE == 5);
    for (uint32_t i = 0; i < NEMO_PLAN_WORKERS + 16; ++i) {
        const auto xy = get_arg_val<uint32_t>(1 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(route_slice::inbox)), tmp);
    }
    noc_async_atomic_barrier();
#endif
    auto table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp + 128 * scratch_rows);
    for (uint32_t e = 0; e < 512; ++e) {
        table[e] = 0;
    }
    auto slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp);
    auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
    uint32_t groups = 0;
#ifdef NEMO_PREFER_LANE
    static_assert(NEMO_PLANNER == 4 && MOE_GROUP == 32 && rows == lane_plan::rows);
    lane_plan::Affinity local;
#elif defined(NEMO_LANE_PLAN)
    lane_plan::Cursor local;
#endif
#if NEMO_SCORE_L1 == 2
    constexpr uint32_t chunk = 32;
#elif defined(NEMO_STREAM_PLAN)
    constexpr uint32_t chunk = route_slice::release;
#else
    constexpr uint32_t chunk = rows;
#endif
    events::Stalls stalls;
    stalls.start();
    for (uint32_t base = 0; base < rows; base += chunk) {
        const uint32_t end = base + chunk < rows ? base + chunk : rows;
#ifdef NEMO_STREAM_PLAN
        const uint32_t batch = base / chunk;
#ifdef NEMO_ROUTE_TEAM
        static_assert(rows == 4096 && NEMO_PLAN_WORKERS == 56);
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(route_slice::ready_word(batch)));
        noc_semaphore_wait_min(ready, route_slice::ready_count(batch));
#else
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + batch / route_slice::slots));
#if NEMO_SCORE_L1 == 2
        static_assert(rows == 128 && chunk == 32 && route_slice::slots == 4);
        noc_semaphore_wait_min(ready, 32 * route_slice::prefix(batch));
#elif defined(NEMO_SHORT_ROUTE)
        static_assert(rows == 128 && chunk == 56 && NEMO_PLAN_WORKERS == 56);
        // The packed third byte counts only the 16 additional selectors.
        const uint32_t final_adjust = batch == 2 ? 40u << route_slice::shift(2) : 0;
        noc_semaphore_wait_min(ready, 56 * route_slice::prefix(batch) - final_adjust);
#else
        noc_semaphore_wait_min(ready, 56 * route_slice::prefix(batch));
#endif
#endif
        if (!base) {
            events::stamp(1);
        }
#endif
        stalls.charge(base ? 1 : 0);
        const uint32_t first_row = scratch_rows == rows ? 0 : base;
#if defined(NEMO_ROUTE_L1) || defined(NEMO_SELECTED_PANEL)
        // The prefix wait already covers both writes of each selection.
        // No other writer may touch a released row.
        stalls.charge(2);
#else
        for (uint32_t i = base; i < end; ++i) {
            noc_async_read(ids.get_noc_addr(i), tmp + 128 * (i - first_row), 128);
        }
        stalls.charge(2);
        noc_async_read_barrier();
#endif
        invalidate_l1_cache();
        stalls.charge(3);
        if (!base) {
            events::stamp(2);
        }
        for (uint32_t i = base; i < end; ++i) {
#if NEMO_PLANNER >= 3
            // A top-10 row contains ten distinct expert IDs. Keep
            // multiple L1 loads in flight, then commit in route order.
            constexpr uint32_t batch = 5;
#else
            constexpr uint32_t batch = 1;
#if NEMO_PLANNER
#pragma GCC unroll 5
#endif
#endif
            for (uint32_t first = 0; first < 10; first += batch) {
                uint32_t expert[batch];
#pragma GCC unroll 5
                for (uint32_t lane = 0; lane < batch; ++lane) {
                    expert[lane] = slots[32 * (i - first_row) + first + lane];
                }
#if NEMO_PLANNER == 4
                uint32_t prior[batch];
#pragma GCC unroll 5
                for (uint32_t lane = 0; lane < batch; ++lane) {
                    prior[lane] = table[expert[lane]];
                }
#endif
#pragma GCC unroll 5
                for (uint32_t lane = 0; lane < batch; ++lane) {
                    const auto j = first + lane;
                    const auto e = expert[lane];
#if NEMO_PLANNER == 4
                    uint32_t item = prior[lane];
#else
                    uint32_t item = table[e];
#endif
#if NEMO_PLANNER >= 2
                    // The low six bits hold the fill count. Preserve the
                    // halfword offset so a nonempty tile needs no multiply.
                    const uint32_t count = item & 63;
#ifdef NEMO_WIDE_PLAN
                    uint32_t offset = (item >> 6) & 0x1ffff;
#else
                    uint32_t offset = item >> 6;
#endif
                    if (count == 0) {
#ifdef NEMO_PREFER_LANE
                        offset = local.take(offset);
                        ++groups;
#elif defined(NEMO_LANE_PLAN)
#ifdef NEMO_SHORT_LIST
                        static_assert(stride == lane_plan::stride && rows == 128 && lane_plan::rows == rows);
#ifdef NEMO_SHORT_EIGHT
                        static_assert(NEMO_LANE_PLAN == 3 && sum_panels::rows == 8 && lane_plan::marks == 16);
#else
                        static_assert(NEMO_LANE_PLAN == 3 && sum_panels::rows == 16 && lane_plan::marks == 9);
#endif
#else
                        static_assert(
                            stride == lane_plan::stride && rows == lane_plan::rows && sum_panels::rows == 128);
#endif
#ifdef NEMO_SHORT_REUSE
                        const auto previous = offset;
                        offset = local.take();
                        if (previous) {
#ifdef NEMO_SHORT_EIGHT
                            offset = lane_plan::insert_repeat(records, table, previous, offset, groups, i / 8);
#else
                            offset = lane_plan::insert_repeat(records, table, previous, offset, groups, i / 16);
#endif
                            // A displaced entry can belong to another
                            // expert in the same five-ID batch.
                            for (uint32_t r = lane + 1; r < batch; ++r) {
                                prior[r] = table[expert[r]];
                            }
                        }
#else
                        offset = local.take();
#endif
                        ++groups;
#else
                        offset = ++groups * stride;
#endif
                        records[offset] = e;
                        item = offset << 6;
                    }
#ifdef NEMO_WIDE_PLAN
                    const uint32_t dest = 10 * i + j;
                    // Bits 6..22 hold the offset. Advancing to 32 entries
                    // cannot carry into it. Bits 23..28 count high slots.
                    const auto updated = item + 1 + ((dest >> 16) << 23);
                    records[offset + 1] = (count + 1) | ((updated >> 23) << 6);
                    records[offset + 2 + count] = static_cast<uint16_t>(dest);
                    table[e] = count + 1 == MOE_GROUP ? 0 : updated;
#else
                    records[offset + 1] = count + 1;
                    records[offset + 2 + count] = 10 * i + j;
#if defined(NEMO_PREFER_LANE) || defined(NEMO_SHORT_REUSE)
                    // Reset the fill count at 32 and retain the six-bit
                    // shifted offset for the next group of this expert.
                    table[e] = (item + 1) & ~32u;
#else
                    table[e] = count + 1 == MOE_GROUP ? 0 : item + 1;
#endif
#endif
#else
                    uint32_t g = item >> 6, count = item & 63;
                    if (count == 0) {
                        g = ++groups;
                        records[g * stride] = e;
                    }
                    records[g * stride + 1] = count + 1;
                    records[g * stride + 2 + count] = 10 * i + j;
                    table[e] = g * 64 + ((count + 1) & (MOE_GROUP - 1));
#endif
                }
            }
#if NEMO_SHORT_ROUTE >= 3
            // Later rows can append to these records, never replace an advertised ID.
            // Advertise just those IDs while the rest of the list grows.
            if (i == 3) {
                lane_plan::save_prefix(records, groups);
                asm volatile("fence" ::: "memory");
                for (uint32_t j = 0; j < NEMO_PLAN_WORKERS; ++j) {
                    if (j < 32 && (j & 3) == 3) {
                        continue;  // weighted sum, no expert payload
                    }
                    const auto xy = get_arg_val<uint32_t>(1 + j);
                    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(5)), 1);
                }
                noc_async_atomic_barrier();
            }
#endif
#ifdef NEMO_STREAM_TAIL
            // Group IDs increase on first use. Each panel needs only
            // groups up to this mark, even if later rows use some of them too.
            constexpr uint32_t width = sum_panels::rows;
#ifdef NEMO_WIDE_PLAN
            static_assert(lane_plan::marks == 1 + rows / width);
#elif defined(NEMO_SUM_SUBPANELS)
            static_assert(stride == 34 && 2 * ((rows + width - 1) / width) <= sum_panels::extra);
#else
            static_assert(stride >= 1 + (rows + width - 1) / width);
#endif
            if ((i + 1) % width == 0 || i + 1 == rows) {
#ifdef NEMO_PREFER_LANE
                static_assert(sum_panels::rows == 128 && lane_plan::marks == 1 + rows / 128);
                local.mark(records, 1 + i / width);
#elif defined(NEMO_SHORT_EIGHT)
                records[sum_panels::cutoff(i / width)] = groups;
#else
                records[sum_panels::mark(rows) + i / width] = groups;
#endif
            }
#endif
        }
        stalls.charge(4);
    }
#ifdef NEMO_SLOT_REUSE
    static_assert(rows == 4096 && stride == slot_order::stride);
    slot_order::plan<NEMO_SLOT_REUSE, NEMO_SLOT_REUSE * 3 / 2, NEMO_SLOT_BALANCE>(
        groups,
        records,
        slot_order::offsets<sum_panels::extra>(records),
        records + sum_panels::mark(rows),
        rows / sum_panels::rows,
        slots,
        table);
#endif
#ifdef NEMO_STREAM_PLAN
    // Every destination counter must be cleared before we release the plan.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), NEMO_PLAN_WORKERS);
#endif
    stalls.charge(5);
    stalls.finish(groups);
    events::stamp(3);
#ifdef NEMO_PREFER_LANE
    local.mark(records, 0);
#else
    records[0] = groups;
#ifdef NEMO_LANE_PLAN
    lane_plan::replicate_header(records);
#endif
#endif
    asm volatile("fence" ::: "memory");
#if NEMO_SHORT_LIST == 2
    // One producer and one signal on each worker. Encode the global
    // count so each reader can fetch only its populated lane prefix.
    static_assert(lane_plan::capacity == 536 && NEMO_PLAN_WORKERS == 56);
#endif
    for (uint32_t i = 0; i < NEMO_PLAN_WORKERS; ++i) {
        uint32_t xy = get_arg_val<uint32_t>(1 + i);
#if NEMO_SHORT_LIST == 2
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), groups + 1);
#else
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), 1);
#endif
    }
    noc_async_atomic_barrier();
    events::flush(1);
}
