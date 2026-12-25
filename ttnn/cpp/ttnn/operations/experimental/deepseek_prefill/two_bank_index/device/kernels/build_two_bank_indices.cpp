// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

using dataflow_kernel_lib::addr_to_l1_ptr;

void kernel_main() {
    constexpr uint32_t window = get_named_compile_time_arg_val("window");
    constexpr uint32_t topk = get_named_compile_time_arg_val("topk");
    constexpr uint32_t width = window + topk;
    constexpr auto dram = TensorAccessorArgs<0>();
    const auto windows = TensorAccessor(dram, get_common_arg_val<uint32_t>(0), window * sizeof(uint32_t));
    const auto indices = TensorAccessor(dram, get_common_arg_val<uint32_t>(1), topk * sizeof(uint32_t));
    const auto joint = TensorAccessor(dram, get_common_arg_val<uint32_t>(2), width * sizeof(uint32_t));
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t buffer = (get_write_ptr(0) + 63u) & ~63u;
    auto* data = addr_to_l1_ptr(buffer);
    for (uint32_t row = first; row < first + count; ++row) {
        // Read directly into the final row layout. Keep both large transfers aligned.
        noc_async_read(windows.get_noc_addr(row), buffer, window * sizeof(uint32_t));
        noc_async_read(indices.get_noc_addr(row), buffer + window * sizeof(uint32_t), topk * sizeof(uint32_t));
        noc_async_read_barrier();

        // Full windows need just the last-word check. Only positions p < 127 have padding.
        uint32_t valid = window;
        while (valid > 0 && data[valid - 1] == UINT32_MAX) {
            --valid;
        }
        if (valid < window) {
            // At most p+1 (valid) top-k entries are causal. Copy them forward before
            // clearing the part of the original prefix that the copy did not overwrite.
            for (uint32_t j = 0; j < valid; ++j) {
                data[valid + j] = data[window + j];
            }
            for (uint32_t j = 2 * valid; j < window + valid; ++j) {
                data[j] = UINT32_MAX;
            }
        }
        noc_async_write(buffer, joint.get_noc_addr(row), width * sizeof(uint32_t));
        noc_async_write_barrier();
    }
}
