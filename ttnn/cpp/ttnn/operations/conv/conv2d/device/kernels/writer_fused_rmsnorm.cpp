// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RMSNorm Writer:
// Streams CHUNK tiles at a time from cb_out to DRAM using async_writes_flushed().

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_row = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    constexpr uint32_t cb_id_out = tt::CBIndex::c_16;
    const uint32_t tile_bytes = get_tile_size(cb_id_out);

    const auto s_out = TensorAccessor(out_args, out_addr);
    CircularBuffer cb_out(cb_id_out);

    bool has_prev = false;
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t row_base = (start_row + r) * Wt;
        for (uint32_t c0 = 0; c0 < Wt; c0 += CHUNK) {
            cb_out.wait_front(has_prev ? (2u * CHUNK) : CHUNK);
            if (has_prev) {
                noc.async_writes_flushed();
                cb_out.pop_front(CHUNK);
            }
            uint32_t l1_addr = cb_out.get_read_ptr();
            for (uint32_t j = 0; j < CHUNK; ++j) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(l1_addr + j * tile_bytes),
                    s_out,
                    tile_bytes,
                    {},
                    {.page_id = row_base + c0 + j});
            }
            has_prev = true;
        }
    }
    if (has_prev) {
        noc.async_writes_flushed();
        cb_out.pop_front(CHUNK);
    }
    noc.async_write_barrier();
}
