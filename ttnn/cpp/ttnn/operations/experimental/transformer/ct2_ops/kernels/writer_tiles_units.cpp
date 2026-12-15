// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t unit_count = get_arg_val<uint32_t>(2);

    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto dst = TensorAccessor(out_args, out_addr);

    constexpr uint32_t cb_out = 16;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const uint8_t wn = static_cast<uint8_t>((my_y[0] & 1u) ^ 1u);

    for (uint32_t i = 0; i < unit_count; ++i) {
        const uint32_t base_tile = (unit_start + i) * Ct;
        cb_wait_front(cb_out, Ct);
        uint32_t l1_addr = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < Ct; ++c) {
            noc_async_write(l1_addr, dst.get_noc_addr(base_tile + c, 0, wn), tile_bytes, wn);
            l1_addr += tile_bytes;
        }
        noc_async_writes_flushed(wn);
        cb_pop_front(cb_out, Ct);
    }
    noc_async_write_barrier(wn);
}
