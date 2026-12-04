// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of key_mask (attn role, -PPLX): the packed tile of unit u = b * St + j goes to every query tile
// row i of mask [B, 1, S, S]: page (b * St + i) * St + j.
// Compile-time args: St, TensorAccessorArgs(mask)
// Runtime args: mask_addr, count, start

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t m_addr = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr auto m_args = TensorAccessorArgs<1>();

    Noc noc;
    CircularBuffer cb_o(tt::CBIndex::c_16);
    const uint32_t o_bytes = get_tile_size(tt::CBIndex::c_16);
    const auto m = TensorAccessor(m_args, m_addr);

    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t b = u / St;
        const uint32_t j = u % St;
        cb_o.wait_front(1);
        for (uint32_t i = 0; i < St; ++i) {
            noc.async_write(cb_o, m, o_bytes, {.offset_bytes = 0}, {.page_id = (b * St + i) * St + j});
        }
        noc.async_writes_flushed();
        cb_o.pop_front(1);
    }
    noc.async_write_barrier();
}
