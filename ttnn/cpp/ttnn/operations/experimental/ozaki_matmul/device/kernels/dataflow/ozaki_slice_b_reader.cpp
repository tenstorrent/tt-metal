// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t b_addr = get_arg_val<uint32_t>(0);
    const uint32_t col_start = get_arg_val<uint32_t>(1);
    const uint32_t ncols = get_arg_val<uint32_t>(2);

    if (ncols == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t CACHE_L1 = get_compile_time_arg_val(2);
    constexpr auto ba = TensorAccessorArgs<3>();
    const auto bs = TensorAccessor(ba, b_addr);

    constexpr uint32_t cb_in = 0;
    const uint32_t tb = get_local_cb_interface(cb_in).fifo_page_size;
    Noc noc;
    DataflowBuffer c0(cb_in);

    for (uint32_t ci = 0; ci < ncols; ++ci) {
        const uint32_t flat_col = col_start + ci;
        const uint32_t batch = flat_col / Nt;
        const uint32_t col = flat_col % Nt;
        const uint32_t base_page = batch * Kt * Nt + col;

        if constexpr (CACHE_L1 != 0) {
            c0.reserve_back(Kt);
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                noc.async_read(bs, c0, tb, {.page_id = base_page + kt * Nt}, {.offset_bytes = kt * tb});
            }
            noc.async_read_barrier();
            c0.push_back(Kt);
        } else {
            // Pass 1 (colmax) + Pass 2 (slice)
            for (uint32_t pass = 0; pass < 2; ++pass) {
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    c0.reserve_back(1);
                    noc.async_read(bs, c0, tb, {.page_id = base_page + kt * Nt}, {.offset_bytes = 0});
                    noc.async_read_barrier();
                    c0.push_back(1);
                }
            }
        }
    }
}
