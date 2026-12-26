// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab MoE reduce, writer: each unit's W tiles into the interleaved [1, 1, rows, 2560] TILE output.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t units = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t W = get_named_compile_time_arg_val("width");
    constexpr uint32_t out_tiles = get_named_compile_time_arg_val("out_tiles");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t base = get_arg_val<uint32_t>(2 + 2 * u) * out_tiles + get_arg_val<uint32_t>(3 + 2 * u);
        cb_wait_front(cb_out, W);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t w = 0; w < W; ++w) {
            noc_async_write(src + w * tile_bytes, out.get_noc_addr(base + w), tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, W);
    }
    noc_async_write_barrier();
}
