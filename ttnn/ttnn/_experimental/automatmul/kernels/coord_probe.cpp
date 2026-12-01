// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// Writes this core's NOC coordinates (as seen by the NOC APIs) to row `idx` of a uint32
// row-major DRAM tensor: [noc0_x, noc0_y, noc1_x, noc1_y, 0...] (16 words per row).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t idx = get_arg_val<uint32_t>(1);
    const auto so = TensorAccessor(out_args, out_addr);
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 16; ++i) {
        p[i] = 0;
    }
    p[0] = my_x[0];
    p[1] = my_y[0];
    p[2] = my_x[1];
    p[3] = my_y[1];
    noc_async_write_page(idx, so, get_write_ptr(cb));
    noc_async_write_barrier();
}
