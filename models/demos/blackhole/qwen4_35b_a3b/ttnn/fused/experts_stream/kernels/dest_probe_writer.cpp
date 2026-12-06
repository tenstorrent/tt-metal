// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Test helper (simulator): writes the 8 tiles of dest_probe_compute.cpp to pages 0..7 of a DRAM tensor (page = one
// bf16 tile, 2048 B). compile args: [cb_out, accessor of the output]; runtime args: [out_addr]
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto s_out = TensorAccessor(out_args, out_addr, 2048);
    for (uint32_t half = 0; half < 2; ++half) {
        cb_wait_front(cb_out, 4);
        for (uint32_t t = 0; t < 4; ++t) {
            noc_async_write(get_read_ptr(cb_out) + t * 2048, s_out.get_noc_addr(half * 4 + t), 2048);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4);
    }
}
