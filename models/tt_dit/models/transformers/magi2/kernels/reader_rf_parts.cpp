// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 refiner sum of parts (rf_kernels.sum_parts), reader: per row-tile r of this core, the P part tiles of x
// [1, P, R, 32] (pages t * RT + r, t = 0 .. P - 1) to CB_X in part order.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const auto [start, count] = core_work();

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t P = get_compile_time_arg_val(1);
    const uint32_t RT = row_tiles();  // length word 1 (compile-time arg 2 unused)
    constexpr auto x_args = TensorAccessorArgs<3>();

    const uint32_t page = get_local_cb_interface(cb_x).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);

    Noc noc;
    CircularBuffer cbx(cb_x);
    for (uint32_t r = start; r < start + count; ++r) {
        cbx.reserve_back(P);
        for (uint32_t t = 0; t < P; ++t) {
            noc.async_read(s_x, cbx, page, {.page_id = t * RT + r}, {.offset_bytes = t * page});
        }
        noc.async_read_barrier();
        cbx.push_back(P);
    }
}
