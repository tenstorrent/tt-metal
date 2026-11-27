// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// The qr sender's DRAM read alone: this core's rounds (r = first, first + step, ...) into `depth` staging slots, one
// transaction id per slot.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t count = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t cols = get_compile_time_arg_val(2);
    constexpr uint32_t row_stride = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t cb = get_compile_time_arg_val(5);
    constexpr uint32_t depth = get_compile_time_arg_val(6);
    constexpr uint8_t read_noc = get_compile_time_arg_val(7);
    constexpr auto args = TensorAccessorArgs<8>();
    const auto acc = TensorAccessor(args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t step = get_arg_val<uint32_t>(2);
    const uint32_t base = get_write_ptr(cb);
    constexpr uint32_t slot = rows * cols * tile_bytes;
    uint32_t n = 0;
    for (uint32_t c = first; c < count; c += step, ++n) {
        const uint32_t s = n % depth;
        if (n >= depth) {
            noc_async_read_barrier_with_trid(1 + s, read_noc);
        }
        noc_async_read_set_trid(1 + s, read_noc);
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t kk = 0; kk < cols; ++kk) {
                noc_async_read_tile(
                    i * row_stride + c * cols + kk, acc, base + s * slot + (i * cols + kk) * tile_bytes, 0, read_noc);
            }
        }
    }
    noc_async_read_barrier(read_noc);
    noc_async_read_set_trid(0, read_noc);
}
