// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Non-posted unicast writes to DRAM with the default transaction ID (0). The kernel only waits for the writes to
// leave the core, so their acks can still be on the way when it returns.

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t PAGE_BYTES = 2048;
    constexpr uint32_t num_pages = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const uint32_t buffer_addr = get_arg_val<uint32_t>(0);
    const auto buffer = TensorAccessor(args, buffer_addr, PAGE_BYTES);

    const uint32_t src = get_write_ptr(tt::CBIndex::c_0);
    for (uint32_t page = 0; page < num_pages; page++) {
        noc_async_write(src, buffer.get_noc_addr(page), PAGE_BYTES);
    }
    noc_async_writes_flushed();
}
