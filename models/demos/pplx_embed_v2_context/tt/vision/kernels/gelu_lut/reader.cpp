// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of gelu_lut: tiles [start, start + count) in blocks of up to BLK.
// Compile-time args: BLK, TensorAccessorArgs(x)
// Runtime args: x_addr, count, start

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    constexpr uint32_t BLK = get_compile_time_arg_val(0);
    constexpr auto x_args = TensorAccessorArgs<1>();

    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    const uint32_t x_bytes = get_tile_size(tt::CBIndex::c_0);
    const auto x = TensorAccessor(x_args, x_addr);

    for (uint32_t t0 = start; t0 < start + count; t0 += BLK) {
        const uint32_t nb = (start + count - t0) < BLK ? (start + count - t0) : BLK;
        cb_x.reserve_back(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            noc.async_read(x, cb_x, x_bytes, {.page_id = t0 + i}, {.offset_bytes = i * x_bytes});
        }
        noc.async_read_barrier();
        cb_x.push_back(nb);
    }
}
