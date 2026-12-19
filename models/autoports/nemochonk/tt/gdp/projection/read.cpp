// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Each decode bank reader owns [up columns, down columns] in K-major
// order within a column. Reuse its range once for each row panel.
void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0), k_down = get_compile_time_arg_val(1);
    constexpr uint32_t up = get_compile_time_arg_val(2), down = get_compile_time_arg_val(3);
    constexpr uint32_t first = get_compile_time_arg_val(4), stop = get_compile_time_arg_val(5);
    constexpr uint32_t chunk = get_compile_time_arg_val(6);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint64_t base = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(0));
#ifdef NEMO_TAGGED
    // As in GPT-OSS stream_linear_reader.cpp, tag contiguous DRAM reads and
    // complete the preceding one after issuing the next. Carry the in-flight
    // chunk across panel boundaries since the receive order stays unchanged.
    static_assert(chunk == 12 || chunk == 8);
    constexpr uint32_t packet = chunk * 1024;
#ifdef NEMO_DENSE_BLOCK
    constexpr uint32_t depth = 2 * up;
#else
    constexpr uint32_t depth = 4;
#endif
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(base, packet, get_arg_val<uint32_t>(4));
    uint32_t buf = get_write_ptr(1), write = buf, previous = 0, next = 1;
#endif
#ifdef DSA_DIAGNOSTIC_HOT
    // Probe only. Fill each slot with real BF16 weights once. Later
    // panels reuse invalid columns, preserving the credit sequence.
    static_assert(stop == first + 1 && m == 2 && up == 3 && k_down == 32 && down == 4 && depth == 4);
    const uint32_t entries = first ? down * k_down : up * 96;
    for (uint32_t start = 0; start < get_arg_val<uint32_t>(3); start += m * 32) {
        for (uint32_t t = 0; t < entries; t += chunk) {
            cb_reserve_back(1, chunk);
            if (!start && t < depth * chunk) {
                const uint32_t tile = (first ? up * 96 : 0) + t;
                noc_async_read(base + get_arg_val<uint32_t>(2) + tile * 2048, get_write_ptr(1), chunk * 2048);
                noc_async_read_barrier();
            }
            cb_push_back(1, chunk);
        }
    }
    return;
#endif
    for (uint32_t pass = first; pass < stop; ++pass) {
        const uint32_t tiles = pass ? down * k_down : up * 96;
        const uint32_t offset = get_arg_val<uint32_t>(2) + (pass ? up * 96 * 2048 : 0);
#ifdef DSA_RETAIN_DOWN
        // Every block is read once. The tag FIFO still only holds the
        // current and previous transaction, independent of CB capacity.
        static_assert(first == 1 && stop == 2 && down * k_down == 128);
        constexpr uint32_t rows = m * 32;
#else
        const uint32_t rows = get_arg_val<uint32_t>(3);
#endif
        for (uint32_t start = 0; start < rows; start += m * 32) {
            for (uint32_t t = 0; t < tiles; t += chunk) {
#ifdef NEMO_TAGGED
#ifdef NEMO_DENSE_BLOCK
                // K-major consumption across all columns, preserving
                // the decode tensor's column-major storage.
                uint32_t tile = (t / chunk % up) * 96 + (t / (chunk * up)) * chunk;
#else
                uint32_t tile = t;
#endif
                cb_reserve_back(1, previous ? 2 * chunk : chunk);
                noc_async_read_set_trid(next);
                for (uint32_t b = 0; b < chunk * 2048; b += packet) {
                    noc_async_read_one_packet_with_state_with_trid(base, offset + tile * 2048 + b, write + b, next);
                }
                write += chunk * 2048;
#ifndef DSA_RETAIN_DOWN
                if (write == buf + depth * chunk * 2048) {
                    write = buf;
                }
#endif
                if (previous) {
                    noc_async_read_barrier_with_trid(previous);
                    cb_push_back(1, chunk);
                }
                previous = next;
                next = next == depth ? 1 : next + 1;
#else
                cb_reserve_back(1, chunk);
                noc_async_read(base + offset + t * 2048, get_write_ptr(1), chunk * 2048);
                noc_async_read_barrier();
                cb_push_back(1, chunk);
#endif
            }
        }
    }
#ifdef NEMO_TAGGED
    noc_async_read_barrier_with_trid(previous);
    cb_push_back(1, chunk);
#endif
}
