// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const InterleavedAddrGen<true> src = {.bank_base_address = get_arg_val<uint32_t>(0), .page_size = 2048};
    const uint32_t base = get_write_ptr(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    for (uint32_t i = 0; i < count; i += 16) {
        for (uint32_t j = 0; j < 16; ++j) {
            noc_async_read_page(start + i + j, src, base + j * 2048);
        }
        noc_async_read_barrier();
    }
}
