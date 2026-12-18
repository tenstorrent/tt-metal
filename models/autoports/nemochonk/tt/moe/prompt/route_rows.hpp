// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#ifdef MOE_PAYLOAD
#include "projection_reader.hpp"
#include "../topk.hpp"
#include "events.hpp"

void route_rows() {
    constexpr auto a = TensorAccessorArgs<5>();
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    const uint32_t first = get_arg_val<uint32_t>(11);
    const uint32_t planner = get_arg_val<uint32_t>(12);
    auto bias = TensorAccessor(a, get_arg_val<uint32_t>(13), 2048);
    auto scores = TensorAccessor(a, get_arg_val<uint32_t>(14), 2048);
    auto selected = TensorAccessor(a, get_arg_val<uint32_t>(15), 128);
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
    for (uint32_t base = 0; base < rows; base += 224) {
#ifdef NEMO_GATE_PANELS
        static_assert(rows <= 2048);
        // Bytes fill from most significant to least. At most 16 writers
        // increment any byte. Semaphores 4-6 are private to route panels
        // on the input and output expert workers.
        const uint32_t p = base / 224;
        auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4 + p / 4));
        noc_semaphore_wait_min(flag, 16u * (0x01010101u & (~0u << (8 * (3 - p % 4)))));
#endif
        const uint32_t end = base + 224 < rows ? base + 224 : rows;
        for (uint32_t row = base + first; row < end; row += 56) {
#else
    for (uint32_t row = first; row < rows; row += 56) {
#endif
            noc_async_read(scores.get_noc_addr(row), scratch + 2048, 2048);
            noc_async_read_barrier();
            select_experts(scratch);
            noc_async_write(scratch + 4096, selected.get_noc_addr(row), 128);
            noc_async_write_barrier();
        }
#ifdef NEMO_STREAM_PLAN
        const uint32_t batch = base / 224;
        noc_semaphore_inc(
            get_noc_addr(planner >> 16, planner & 65535, get_semaphore(8 + batch / 4)), 1u << (8 * (3 - batch % 4)));
    }
#else
    noc_semaphore_inc(get_noc_addr(planner >> 16, planner & 65535, get_semaphore(4)), 1);
#endif
    noc_async_atomic_barrier();
}
#endif
