// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "history_layout.hpp"

constexpr uint32_t slots = get_compile_time_arg_val(0);
constexpr uint32_t capacity = get_compile_time_arg_val(1);
constexpr uint32_t width = get_compile_time_arg_val(2);
constexpr bool rank_bound = get_compile_time_arg_val(3);
constexpr auto meta_args = TensorAccessorArgs<4>();
constexpr auto new_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
constexpr auto store_args = TensorAccessorArgs<new_args.next_compile_time_args_offset()>();
constexpr auto live_args = TensorAccessorArgs<store_args.next_compile_time_args_offset()>();
constexpr auto prefix_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();

void kernel_main() {
    auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(0), 12);
    auto incoming = TensorAccessor(new_args, get_arg_val<uint32_t>(1), width);
    auto storage = TensorAccessor(store_args, get_arg_val<uint32_t>(2), width);
    auto live = TensorAccessor(live_args, get_arg_val<uint32_t>(3), width);
    auto prefix = TensorAccessor(prefix_args, get_arg_val<uint32_t>(4), 4);
    const uint32_t chip = get_arg_val<uint32_t>(5), worker = get_arg_val<uint32_t>(6);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    noc_async_read(meta.get_noc_addr(0), buf, 12);
    noc_async_read_barrier();
    const uint32_t slot = words[0], first = words[1] / 2, stop = words[2] / 64 * 32;
    if (slot >= slots || stop > capacity || stop > first + 2560) {
        return;
    }
    if (worker == 0) {
        // The gather rounds prefix + one slab up to whole slabs, including
        // one unused slab for an empty request. Only committed pairs can be selected.
        if constexpr (rank_bound) {
            // Empty records have no committed pairs; their composer discards all candidates.
            words[0] = stop ? stop : 1;
        } else {
            words[0] = stop > flash_pairs::slab ? stop - flash_pairs::slab : 0;
        }
        noc_async_write(buf, prefix.get_noc_addr(0), 4);
        noc_async_write_barrier();
    }
    // A resumed request may start halfway through a stripe. Route absolute
    // rows, taking the old prefix from this slot and new rows from the gather.
    const uint32_t base = slot * flash_pairs::stride(capacity);
    for (uint32_t local = worker * 16;; local += 32 * 16) {
        const uint32_t begin = flash_pairs::absolute_row(chip, local);
        if (begin >= stop) {
            break;
        }
        for (uint32_t j = 0; j < 16; ++j) {
            const auto addr =
                begin + j < first ? storage.get_noc_addr(base + local + j) : incoming.get_noc_addr(begin + j - first);
            noc_async_read(addr, buf + j * width, width);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < 16; ++j) {
            if (begin + j >= first) {
                noc_async_write(buf + j * width, storage.get_noc_addr(base + local + j), width);
            }
            noc_async_write(buf + j * width, live.get_noc_addr(local + j), width);
        }
        noc_async_write_barrier();
    }
}
