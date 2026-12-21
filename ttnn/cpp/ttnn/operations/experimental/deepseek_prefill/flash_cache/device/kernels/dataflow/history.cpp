// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t slots = get_compile_time_arg_val(0);
constexpr uint32_t capacity = get_compile_time_arg_val(1);
constexpr uint32_t ratio = get_compile_time_arg_val(2);
constexpr uint32_t width = get_compile_time_arg_val(3);
constexpr auto meta_args = TensorAccessorArgs<4>();
constexpr auto new_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
constexpr auto store_args = TensorAccessorArgs<new_args.next_compile_time_args_offset()>();
constexpr auto live_args = TensorAccessorArgs<store_args.next_compile_time_args_offset()>();

void kernel_main() {
    auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(0), 12);
    auto incoming = TensorAccessor(new_args, get_arg_val<uint32_t>(1), width);
    auto storage = TensorAccessor(store_args, get_arg_val<uint32_t>(2), width);
    auto live = TensorAccessor(live_args, get_arg_val<uint32_t>(3), width);
    const uint32_t worker = get_arg_val<uint32_t>(5);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    noc_async_read(meta.get_noc_addr(0), buf, 12);
    noc_async_read_barrier();
    const uint32_t slot = words[0], first = words[1] / ratio, stop = words[2] / 64 * 64 / ratio;
    if (slot >= slots || stop > capacity || stop > first + 5120 / ratio) {
        return;
    }
    // Each worker owns a disjoint subset of history positions. Copy previous rows
    // directly from the requested slot and forward new rows to both destinations.
    // No consumer reads the staging table until all workers have completed.
    const uint32_t base = slot * capacity;
    for (uint32_t begin = worker * 16; begin < stop; begin += 32 * 16) {
        const uint32_t n = stop - begin < 16 ? stop - begin : 16;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t i = begin + j;
            auto addr = i < first ? storage.get_noc_addr(base + i) : incoming.get_noc_addr(i - first);
            noc_async_read(addr, buf + j * width, width);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t i = begin + j;
            if (i >= first) {
                noc_async_write(buf + j * width, storage.get_noc_addr(base + i), width);
            }
            noc_async_write(buf + j * width, live.get_noc_addr(i), width);
        }
        noc_async_write_barrier();
    }
}
