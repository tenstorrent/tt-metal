// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Timing fixture only. Replicate one initialized 128-token block physically
// so a long synthetic history entails genuine, distinct DRAM reads.
void kernel_main() {
    const auto core = get_arg_val<uint32_t>(0);
    const auto pages = get_arg_val<uint32_t>(1);
    const auto buf = get_write_ptr(0);
    constexpr uint32_t buffers = get_compile_time_arg_val(0);
    constexpr uint32_t low_keys = get_compile_time_arg_val(1);
    constexpr uint32_t low_values = get_compile_time_arg_val(2);
    constexpr uint32_t primary = 12 + low_keys;
    static_assert(primary >= 12 && primary <= 18);
    static_assert(low_values <= low_keys && buffers == primary + low_values);
    for (uint32_t t = 2; t < 2 + buffers; t++) {
        const InterleavedAddrGen<true> data = {.bank_base_address = get_arg_val<uint32_t>(t), .page_size = 2048};
        noc_async_read_page(core % 16, data, buf);
        noc_async_read_barrier();
        for (uint32_t page = 1 + core / 16; page < pages; page += 6) {
            noc_async_write_page(page * 16 + core % 16, data, buf);
        }
        noc_async_write_barrier();
    }
}
