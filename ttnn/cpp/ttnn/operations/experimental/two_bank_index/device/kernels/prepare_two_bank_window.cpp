// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include <algorithm>

using dataflow_kernel_lib::addr_to_l1_ptr;

void kernel_main() {
    constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
    constexpr uint32_t local = get_named_compile_time_arg_val("local");
    constexpr uint32_t base = get_named_compile_time_arg_val("base");
    constexpr uint32_t window = get_named_compile_time_arg_val("window");
    constexpr uint32_t width = get_named_compile_time_arg_val("width");
    constexpr uint32_t stride = get_named_compile_time_arg_val("stride");
    constexpr auto dram = TensorAccessorArgs<0>();
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t scratch = (get_write_ptr(0) + 63u) & ~63u;
    const uint32_t ids = scratch + 192;
    const uint32_t perm = ids + window * 4;

    // All inputs are interleaved DRAM. Read the two bounds and the chip's SP and TP offsets.
    for (uint32_t i = 0; i < 3; ++i) {
        const auto page = TensorAccessor(dram, get_common_arg_val<uint32_t>(i), 64);
        noc_async_read(page.get_noc_addr(0), scratch + i * 64, i == 2 ? 8 : 4);
    }
    const auto source = TensorAccessor(dram, get_common_arg_val<uint32_t>(3), stride);
    const auto permutation = TensorAccessor(dram, get_common_arg_val<uint32_t>(4), 2 * window * 4);
    noc_async_read_barrier();
    const uint32_t start = *addr_to_l1_ptr(scratch);
    const uint32_t end = *addr_to_l1_ptr(scratch + 64);
    const uint32_t shard = *addr_to_l1_ptr(scratch + 128);
    const uint32_t tp_offset = *addr_to_l1_ptr(scratch + 132);
    const uint32_t rotation = start % chunk;
    if (first == 0) {
        *addr_to_l1_ptr(scratch) = rotation;
        *addr_to_l1_ptr(scratch + 64) = rotation + (end - start);
        for (uint32_t i = 0; i < 2; ++i) {
            const auto out = TensorAccessor(dram, get_common_arg_val<uint32_t>(5 + i), 64);
            noc_async_write(scratch + i * 64, out.get_noc_addr(0), 4);
        }
    }

    // Only the SP block containing the boundary is rotated internally.
    const uint32_t offset = shard == rotation / local * local ? rotation % local : 0;
    for (uint32_t row = first; row < first + count; ++row) {
        const uint32_t a = (tp_offset + row + offset) % local;
        const uint32_t pos = start + (shard + a + chunk - rotation) % chunk;
        const uint32_t shift = window - 1 - std::min(pos, window - 1);
        // A padded query repeats the last valid key. History may wrap before workspace row zero.
        for (uint32_t j = 0; j < window; ++j) {
            const uint32_t q = std::min(std::max(pos + j, window - 1) - (window - 1), end - 1);
            const uint32_t rel = q - (start - rotation);
            addr_to_l1_ptr(ids)[j] = base + (rel >= 2 * chunk ? rel + 2 * chunk : rel);
        }
        for (uint32_t j = 0; j < 2 * window; ++j) {
            addr_to_l1_ptr(perm)[j] = std::min(j + shift, width);
        }
        noc_async_write(ids, source.get_noc_addr(row), window * 4);
        noc_async_write(perm, permutation.get_noc_addr(row), 2 * window * 4);
        noc_async_write_barrier();
    }
}
