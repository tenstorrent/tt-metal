// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include <algorithm>
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

using dataflow_kernel_lib::addr_to_l1_ptr;

void kernel_main() {
    constexpr uint32_t chips = 32, window = 128;
    constexpr uint32_t stripe = get_named_compile_time_arg_val("stripe");
    constexpr uint32_t chunk = chips * stripe;
    constexpr uint32_t stride = get_named_compile_time_arg_val("stride");
    constexpr uint32_t payload = get_named_compile_time_arg_val("payload");
    constexpr uint32_t layers = get_named_compile_time_arg_val("layers");
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr auto ws_args = TensorAccessorArgs<0>();
    constexpr auto hist_args = TensorAccessorArgs<ws_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    const auto ws = TensorAccessor(ws_args, get_common_arg_val<uint32_t>(0), stride);
    const auto hist = TensorAccessor(hist_args, get_common_arg_val<uint32_t>(1), stride);
    const uint32_t scalars = (get_write_ptr(0) + 63u) & ~63u;
    const uint32_t staging = scalars + 192;
    for (uint32_t i = 0; i < 3; ++i) {
        const auto meta = TensorAccessor(meta_args, get_common_arg_val<uint32_t>(2 + i));
        noc_async_read(meta.get_noc_addr(0), scalars + i * 64, 4);
    }
    const uint32_t me = get_arg_val<uint32_t>(0);
    noc_async_read_barrier();
    const uint32_t slot = *addr_to_l1_ptr(scalars);
    const uint32_t start = *addr_to_l1_ptr(scalars + 64);
    const uint32_t end = *addr_to_l1_ptr(scalars + 128);
    if (slot >= slots || end < start || end - start > chunk) {
        return;
    }
    const uint32_t entry = slot * layers + get_common_arg_val<uint32_t>(5);
    const auto transfer = [&](bool save, uint32_t index) {
        const uint32_t base = index * window;
        if (!save && !start) {
            // Clear even inactive chips for this slot, since an earlier request
            // may have ended on a different stripe.
            for (uint32_t i = 0; i < stride / 4; ++i) {
                addr_to_l1_ptr(staging)[i] = 0;
            }
            for (uint32_t i = 0; i < window; ++i) {
                noc_async_write(staging, hist.get_noc_addr(base + i), stride);
            }
            noc_async_write_barrier();
            return;
        }
        const uint32_t n = save ? std::min(window, end - start) : std::min(window - 1, start);
        const uint32_t first = (save ? end : start) - n;
        // The rotated workspace subtracts a whole number of chunks. Both
        // halves map an absolute row to the same SP-major chip and stripe offset.
        const uint32_t offset = (start % chunk + 2 * chunk + first - start) % (2 * chunk);
        // A 32-row DRAM shard never straddles a stripe, half, or history wrap.
        const auto span = [&](uint32_t i) { return std::min(n - i, 32u - (first + i) % 32u); };
        const auto mine = [&](uint32_t i) { return (offset + i) / stripe % chips == me; };
        const auto page = [&](uint32_t i) { return ((offset + i) / chunk % 2) * stripe + (offset + i) % stripe; };
        const auto history = [&](uint32_t i) { return base + (first + i) % window; };
        bool active = false;
        for (uint32_t i = 0; i < n; i += span(i)) {
            if (mine(i)) {
                active = true;
                noc_async_read(
                    save ? ws.get_noc_addr(page(i)) : hist.get_noc_addr(history(i)),
                    staging + i * stride,
                    span(i) * stride);
            }
        }
        if (!active) {
            return;
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; i += span(i)) {
            if (mine(i)) {
                const uint32_t address = staging + i * stride;
                if constexpr (stride > payload) {
                    for (uint32_t r = 0; r < span(i); ++r) {
                        for (uint32_t j = payload / 4; j < stride / 4; ++j) {
                            addr_to_l1_ptr(address + r * stride)[j] = 0;
                        }
                    }
                }
                noc_async_write(
                    address, save ? hist.get_noc_addr(history(i)) : ws.get_noc_addr(page(i)), span(i) * stride);
            }
        }
        // Drain all local DRAM writes before reusing staging or returning to the caller.
        noc_async_write_barrier();
    };
    transfer(get_named_compile_time_arg_val("save"), entry);
    if constexpr (get_named_compile_time_arg_val("paired")) {
        transfer(false, entry + 1);
    }
}
