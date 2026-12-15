// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_start = get_arg_val<uint32_t>(1);
    const uint32_t tile_count = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_tmp_id = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto sout = TensorAccessor(out_args, out_addr);
    const Noc noc;
    CircularBuffer cb_tmp(cb_tmp_id);

    for (uint32_t i = 0; i < tile_count; ++i) {
        cb_tmp.wait_front(1);
        noc.async_write(cb_tmp, sout, TILE_BYTES, {.offset_bytes = 0}, {.page_id = tile_start + i});
        noc.async_write_barrier();
        cb_tmp.pop_front(1);
    }
}
