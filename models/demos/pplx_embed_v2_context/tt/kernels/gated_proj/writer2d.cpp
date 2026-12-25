// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gate 2D, writer (NOC_1): St gated tiles per owned row at (row, slice * St + c) of y [M, Nt tiles].
// CTAs: Nt, St, TensorAccessorArgs y. RTAs: y addr, row0, nrows, slice

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);
    const uint32_t slice = get_arg_val<uint32_t>(3);
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr auto y_args = TensorAccessorArgs<2>();
    constexpr uint32_t COL0 = get_compile_time_arg_val(y_args.next_compile_time_args_offset());  // first output column

    Noc noc;
    CircularBuffer cb_y(tt::CBIndex::c_16);
    const uint32_t yb = get_tile_size(tt::CBIndex::c_16);
    const auto y = TensorAccessor(y_args, y_addr);
    for (uint32_t r = 0; r < nrows; ++r) {
        cb_y.wait_front(St);
        for (uint32_t c = 0; c < St; ++c) {
            noc.async_write(cb_y, y, yb, {.offset_bytes = c * yb}, {.page_id = (row0 + r) * Nt + COL0 + slice * St + c});
        }
        noc.async_writes_flushed();
        cb_y.pop_front(St);
    }
    noc.async_write_barrier();
}
