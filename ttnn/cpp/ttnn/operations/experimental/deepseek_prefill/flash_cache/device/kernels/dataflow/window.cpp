// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "compose_indices.hpp"

constexpr uint32_t slots = get_compile_time_arg_val(0);
constexpr bool write_indices = get_compile_time_arg_val(1);
constexpr auto meta_args = TensorAccessorArgs<2>();
constexpr auto kv_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
constexpr auto ring_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
constexpr auto ids_args = TensorAccessorArgs<ring_args.next_compile_time_args_offset()>();

void kernel_main() {
    constexpr uint32_t width = 1024, tokens = 5120, local = 160, window = 128, depth = tokens + window;
    auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(0), 12);
    auto kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(1), width);
    auto ring = TensorAccessor(ring_args, get_arg_val<uint32_t>(2), width);
    const uint32_t chip = get_arg_val<uint32_t>(4), worker = get_arg_val<uint32_t>(5);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    noc_async_read(meta.get_noc_addr(0), buf, 12);
    noc_async_read_barrier();
    const uint32_t slot = words[0], start = words[1], end = words[2] / 64 * 64;
    if (slot >= slots || (end > start && end - start > tokens)) {
        return;
    }
    const uint32_t base = slot * depth;
    const uint32_t valid = end > start ? end - start : 0;
    // Thirty-two independent copy workers, each owning 160 consecutive rows.
    // At most one chunk of rewind is allowed. The 128 lookback rows survive
    // even when the full 5120 rows wrap within the slot.
    for (uint32_t first = worker * local; first < (worker + 1) * local && first < valid; first += 16) {
        const uint32_t n = valid - first < 16 ? valid - first : 16;
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read(kv.get_noc_addr(first + k), buf + k * width, width);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write(buf + k * width, ring.get_noc_addr(base + (start + first + k) % depth), width);
        }
        noc_async_write_barrier();
    }
    if constexpr (write_indices) {
        auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(3), window * 4);
        for (uint32_t row = worker; row < local; row += 32) {
            const uint32_t pos = start + chip * local + row;
            const uint32_t count = flash_history::window_prefix(words, slot, start, pos, end);
            for (uint32_t k = count; k < window; ++k) {
                words[k] = flash_history::invalid;
            }
            noc_async_write(buf, ids.get_noc_addr(row), window * 4);
            noc_async_write_barrier();
        }
    }
}
