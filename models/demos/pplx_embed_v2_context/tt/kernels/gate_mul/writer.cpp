// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of gate_mul (attn role, -PPLX): tiles [start, start + count) of out, blocks of up to BLK.
// Compile-time args: BLK, TensorAccessorArgs(out)
// Runtime args: out_addr, count, start

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    constexpr uint32_t BLK = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();

    Noc noc;
    CircularBuffer cb_o(tt::CBIndex::c_16);
    const uint32_t o_bytes = get_tile_size(tt::CBIndex::c_16);
    const auto o = TensorAccessor(o_args, o_addr);

    for (uint32_t t0 = start; t0 < start + count; t0 += BLK) {
        const uint32_t nb = (start + count - t0) < BLK ? (start + count - t0) : BLK;
        cb_o.wait_front(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            noc.async_write(cb_o, o, o_bytes, {.offset_bytes = i * o_bytes}, {.page_id = t0 + i});
        }
        noc.async_writes_flushed();
        cb_o.pop_front(nb);
    }
    noc.async_write_barrier();
}
