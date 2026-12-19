// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "route_slice.hpp"
#ifdef MOE_PAYLOAD
#include "projection_reader.hpp"
#include "../topk.hpp"
#include "events.hpp"

template <uint32_t base_arg = 11>
void route_rows() {
    constexpr auto a = TensorAccessorArgs<5>();
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    const uint32_t first = get_arg_val<uint32_t>(base_arg + 0);
    const uint32_t planner = get_arg_val<uint32_t>(base_arg + 1);
    auto bias = TensorAccessor(a, get_arg_val<uint32_t>(base_arg + 2), 2048);
    auto scores = TensorAccessor(a, get_arg_val<uint32_t>(base_arg + 3), 2048);
    auto selected = TensorAccessor(a, get_arg_val<uint32_t>(base_arg + 4), 128);
    const uint32_t scratch = get_write_ptr(22);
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
#ifdef NEMO_SHORT_ROUTE
    static_assert(rows == 128 && chunk == 56);
    constexpr uint32_t primary = NEMO_SHORT_ROUTE == 1 ? 112 : 56;
    for (uint32_t base = 0; base < primary; base += chunk) {
#else
    for (uint32_t base = 0; base < rows; base += chunk) {
#endif
#ifdef NEMO_GATE_PANELS
        static_assert(rows <= route_slice::rows * 4 * route_slice::slots);
        static_assert(rows <= chunk * 4 * route_slice::slots && chunk % 56 == 0);
        const uint32_t p = base / chunk;
        auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4 + p / route_slice::slots));
        noc_semaphore_wait_min(flag, 16u * route_slice::prefix(p));
#endif
        const uint32_t end = base + chunk < rows ? base + chunk : rows;
        for (uint32_t row = base + first; row < end; row += 56) {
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
            select_experts(scratch);
            noc_async_write(scratch + 4096, selected.get_noc_addr(row), 128);
#ifdef NEMO_ROUTE_L1
            route_slice::deliver(planner, row, scratch + 4096);
#endif
            noc_async_write_barrier();
        }
#ifdef NEMO_STREAM_PLAN
#if NEMO_SCORE_L1 == 2
        const uint32_t batch = first / 32;
#else
        const uint32_t batch = base / chunk;
#endif
        noc_semaphore_inc(
            get_noc_addr(planner >> 16, planner & 65535, get_semaphore(8 + batch / route_slice::slots)),
            1u << route_slice::shift(batch));
    }
#else
    noc_semaphore_inc(get_noc_addr(planner >> 16, planner & 65535, get_semaphore(4)), 1);
#endif
    noc_async_atomic_barrier();
}
#endif
