// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "compose_indices.hpp"
#include "window_requests.hpp"

void kernel_main() {
    using namespace flash_window;
    constexpr auto ma = TensorAccessorArgs<2>();
    constexpr auto ca = TensorAccessorArgs<ma.next_compile_time_args_offset()>();
    constexpr auto oa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    constexpr auto ra = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    const auto meta = TensorAccessor(ma, get_arg_val<uint32_t>(0), 12);
    const auto compact = TensorAccessor(ca, get_arg_val<uint32_t>(1), 1024);
    const auto offsets = TensorAccessor(oa, get_arg_val<uint32_t>(2), 4 * requests);
    const auto shard = TensorAccessor(sa, get_arg_val<uint32_t>(3), 1024);
    const auto ring = TensorAccessor(ra, get_arg_val<uint32_t>(4), 1024);
    const auto indices = TensorAccessor(ia, get_arg_val<uint32_t>(5), 512);
    const uint32_t chip = get_arg_val<uint32_t>(6), worker = get_arg_val<uint32_t>(7);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u, rowbuf = buf + 4 * requests;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    noc_async_read(meta.get_noc_addr(0), buf, 12);
    noc_async_read_barrier();
    const uint32_t slot = words[0], start = words[1], end = words[2] / 64 * 64;
    if (slot >= get_compile_time_arg_val(0)) {
        return;
    }
    noc_async_read(offsets.get_noc_addr(0), buf, 4 * requests);
    noc_async_read_barrier();
    for (uint32_t i = worker; i < requests; i += 32) {
        const uint32_t pos = position(i, chip, start, end);
        if (pos == invalid) {
            continue;
        }
        const bool retain = i >= commit && i < requests - 1;
        // A position may appear in multiple request lists. Only the first
        // writer updates the shared local ring page.
        const uint32_t qstart = start + chip * stripe;
        const bool visible = pos < end && pos + 127 >= qstart && pos < qstart + stripe;
        if (!retain && i >= queries && visible) {
            continue;
        }
        if (i == requests - 1 && pos < end && end - pos <= snapshot) {
            continue;
        }
        noc_async_read(compact.get_noc_addr(words[i]), rowbuf, 1024);
        noc_async_read_barrier();
        const uint32_t r = pos % depth;
        const uint32_t page = slot * 480 + (r / chunk) * stripe + r % stripe;
        const uint64_t dest = retain ? shard.get_noc_addr(page) : ring.get_noc_addr(slot * 5248 + pos % 5248);
        noc_async_write(rowbuf, dest, 1024);
        noc_async_write_barrier();
    }
    if constexpr (get_compile_time_arg_val(1)) {
        for (uint32_t row = worker; row < stripe; row += 32) {
            const uint32_t count = flash_history::window_prefix(words, slot, start, start + chip * stripe + row, end);
            for (uint32_t i = count; i < 128; ++i) {
                words[i] = invalid;
            }
            noc_async_write(buf, indices.get_noc_addr(row), 512);
            noc_async_write_barrier();
        }
    }
}
