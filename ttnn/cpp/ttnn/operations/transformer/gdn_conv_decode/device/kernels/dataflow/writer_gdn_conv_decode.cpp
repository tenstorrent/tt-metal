// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Writer for gdn_conv_decode. Per work unit (tile column t) it writes the conv output tile to page t of the output.
//
// Runtime args:
//   0  out_addr   1  start_unit   2  num_units
//
// Compile-time args: TensorAccessorArgs for the output.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = tt::CBIndex::c_16;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_unit = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    constexpr uint32_t tile_bytes = get_tile_size(cb_out);

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);

    Noc noc;
    CircularBuffer out_cb(cb_out);

    for (uint32_t t = start_unit; t < start_unit + num_units; t++) {
        out_cb.wait_front(1);
        noc.async_write(
            use<CircularBuffer::AddrSelector::READ_PTR>(out_cb), out, tile_bytes, {.offset_bytes = 0}, {.page_id = t});
        noc.async_write_barrier();
        out_cb.pop_front(1);
    }
}
