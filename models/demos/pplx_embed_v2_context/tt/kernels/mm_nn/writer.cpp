// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Narrow-N matmul (, tt/mm_nn.py), writer (RISCV_1, NOC_1): tile (row r, col c) -> y[(r0 + r) * Nt + n0 + c].
// CTAs: Nt, TensorAccessorArgs(y). RTAs: y_addr, r0, nr, n0, nc
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t r0 = get_arg_val<uint32_t>(1);
    const uint32_t nr = get_arg_val<uint32_t>(2);
    const uint32_t n0 = get_arg_val<uint32_t>(3);
    const uint32_t nc = get_arg_val<uint32_t>(4);
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr auto y_args = TensorAccessorArgs<1>();
    if (nr == 0 || nc == 0) {
        return;
    }
    Noc noc;
    CircularBuffer cb_y(tt::CBIndex::c_16);
    const uint32_t yb = get_tile_size(tt::CBIndex::c_16);
    const auto ya = TensorAccessor(y_args, y_addr);
    for (uint32_t r = 0; r < nr; ++r) {
        for (uint32_t c = 0; c < nc; ++c) {
            cb_y.wait_front(1);
            noc.async_write(cb_y, ya, yb, {.offset_bytes = 0}, {.page_id = (r0 + r) * Nt + n0 + c});
            noc.async_writes_flushed();
            cb_y.pop_front(1);
        }
    }
    noc.async_write_barrier();
}
