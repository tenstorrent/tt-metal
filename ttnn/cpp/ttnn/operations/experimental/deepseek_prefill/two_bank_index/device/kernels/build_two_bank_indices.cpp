// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

using dataflow_kernel_lib::addr_to_l1_ptr;

void kernel_main() {
    constexpr uint32_t window = get_named_compile_time_arg_val("window");
    constexpr uint32_t topk = get_named_compile_time_arg_val("topk");
    constexpr uint32_t width = window + topk;
    constexpr uint32_t stride = get_named_compile_time_arg_val("stride");
    constexpr auto dram = TensorAccessorArgs<0>();
    const auto windows = TensorAccessor(dram, get_common_arg_val<uint32_t>(0), stride);
    const auto indices = TensorAccessor(dram, get_common_arg_val<uint32_t>(1), topk * 4);
    const auto joint = TensorAccessor(dram, get_common_arg_val<uint32_t>(2), width * 4);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t buffer = (get_write_ptr(0) + 63u) & ~63u;
    auto* data = addr_to_l1_ptr(buffer);
    for (uint32_t row = first; row < first + count; ++row) {
        // Read directly into the final row layout. Keep both large transfers aligned.
        const uint64_t src = windows.get_noc_addr(row);
        noc_async_read(src, buffer, window * 4);
        noc_async_read(src + window * 4, buffer + width * 4, 4);
        noc_async_read(indices.get_noc_addr(row), buffer + window * 4, topk * 4);
        noc_async_read_barrier();

        // At positions p < 127 there are at most p+1 causal top-k entries. Everything
        // past the first 2*window columns is already a sentinel, so leave it in place.
        const uint32_t valid = data[width];
        ASSERT(valid > 0 && valid <= window);
        if (valid < window) {
            const uint32_t shift = window - valid;
            for (uint32_t j = valid; j < 2 * window; ++j) {
                data[j] = j + shift < width ? data[j + shift] : UINT32_MAX;
            }
        }
        noc_async_write(buffer, joint.get_noc_addr(row), width * 4);
        noc_async_write_barrier();
    }
}
