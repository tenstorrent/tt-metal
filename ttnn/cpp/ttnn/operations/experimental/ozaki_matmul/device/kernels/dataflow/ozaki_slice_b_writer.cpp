// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t col_start = get_arg_val<uint32_t>(1);
    const uint32_t ncols = get_arg_val<uint32_t>(2);

    if (ncols == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t NS = get_compile_time_arg_val(2);
    constexpr auto oa = TensorAccessorArgs<3>();
    const auto os = TensorAccessor(oa, out_addr);

    constexpr uint32_t cb_out = 16;
    const uint32_t ob = get_local_cb_interface(cb_out).fifo_page_size;
    Noc noc;
    DataflowBuffer co(cb_out);

    for (uint32_t ci = 0; ci < ncols; ++ci) {
        const uint32_t flat_col = col_start + ci;
        const uint32_t batch = flat_col / Nt;
        const uint32_t col = flat_col % Nt;
        const uint32_t batch_base = batch * NS * Kt * Nt + col;

        for (uint32_t kt = 0; kt < Kt; ++kt) {
            co.wait_front(NS);
            for (uint32_t j = 0; j < NS; ++j) {
                const uint32_t page_id = batch_base + (j * Kt + kt) * Nt;
                noc.async_write(co, os, ob, {.offset_bytes = j * ob}, {.page_id = page_id});
            }
            noc.async_writes_flushed();
            co.pop_front(NS);
        }
    }
    noc.async_write_barrier();
}
