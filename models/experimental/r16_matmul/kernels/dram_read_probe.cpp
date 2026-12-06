// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Probe: reads a DRAM tensor into L1 and discards it, to time DRAM reads by request size.
// A request covers request_tiles pages of one bank: pages p, p + banks, p + 2 * banks, ... are
// one run of memory there.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t request_tiles = get_compile_time_arg_val(1);
    // Requests issued between two waits for all of them.
    constexpr uint32_t window = get_compile_time_arg_val(2);
    // Banks a reader goes round: all of them, or 1 to stay on one bank.
    constexpr uint32_t banks_used = get_compile_time_arg_val(3);
    constexpr auto tensor_args = TensorAccessorArgs<4>();

    const uint32_t num_requests = get_arg_val<uint32_t>(2);
    if (num_requests == 0) {
        return;
    }
    const auto tensor = TensorAccessor(tensor_args, get_arg_val<uint32_t>(0));
    const uint32_t first_page = get_arg_val<uint32_t>(1);
    const uint32_t request_bytes = request_tiles * get_tile_size(cb);
    const uint32_t l1_addr = get_write_ptr(cb);

    DeviceZoneScopedN("PROBE-READ");
    for (uint32_t i = 0; i < num_requests; ++i) {
        const uint32_t page = first_page + (i / banks_used) * NUM_DRAM_BANKS * request_tiles + i % banks_used;
        noc_async_read(tensor.get_noc_addr(page), l1_addr + (i % window) * request_bytes, request_bytes);
        if ((i + 1) % window == 0) {
            noc_async_read_barrier();
        }
    }
    noc_async_read_barrier();
}
