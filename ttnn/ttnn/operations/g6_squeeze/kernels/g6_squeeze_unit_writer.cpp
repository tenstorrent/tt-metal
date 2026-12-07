// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_squeeze unit writer (Refinement 4): drains cb_out_units, one output unit per page.
//   TILE modes: unit u is output tile u (one whole page).
//   RM gather:  unit u is chunk (u % CPS) of output row (u / CPS): CHUNK elements at element e0 of the
//               row, i.e. page row * PPR + e0 / PAGE_E at byte offset (e0 % PAGE_E) * ESIZE (64 B
//               multiples, so DRAM/L1 write alignment holds). PPR > 1 only for a width-sharded output.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t IS_RM = get_compile_time_arg_val(0);
constexpr uint32_t UNIT_BYTES = get_compile_time_arg_val(1);
constexpr uint32_t ESIZE = get_compile_time_arg_val(2);
constexpr uint32_t OUT_W = get_compile_time_arg_val(3);
constexpr uint32_t CHUNK = get_compile_time_arg_val(4);
constexpr uint32_t CPS = get_compile_time_arg_val(5);
constexpr uint32_t PAGE_E = get_compile_time_arg_val(6);  // RM: elements per output page (W, or the shard width)
constexpr uint32_t PPR = get_compile_time_arg_val(7);     // RM: output pages per row (1 unless width-sharded)
constexpr auto out_args = TensorAccessorArgs<8>();

constexpr uint32_t cb_out_units = 0;

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_unit = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    const auto dst = TensorAccessor(out_args, dst_addr);
    for (uint32_t u = start_unit; u < start_unit + num_units; ++u) {
        cb_wait_front(cb_out_units, 1);
        const uint32_t l1 = get_read_ptr(cb_out_units);
        if constexpr (IS_RM) {
            const uint32_t e0 = (u % CPS) * CHUNK;
            const uint32_t cnt = (OUT_W - e0) < CHUNK ? (OUT_W - e0) : CHUNK;
            // A chunk never crosses an output page (CHUNK divides PAGE_E when PPR > 1).
            noc_async_write(l1, dst.get_noc_addr((u / CPS) * PPR + e0 / PAGE_E, (e0 % PAGE_E) * ESIZE), cnt * ESIZE);
        } else {
            noc_async_write(l1, dst.get_noc_addr(u), UNIT_BYTES);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out_units, 1);
    }
    noc_async_write_barrier();
}
