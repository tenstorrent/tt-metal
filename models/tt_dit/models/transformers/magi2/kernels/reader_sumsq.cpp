// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 row sum of squares (eltwise_kernel.row_sumsq): per row-tile r of this core, the WT bf16 tiles of row r
// (pages r * WT + k) in blocks of BLOCK.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const auto [start, count] = core_work();

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t WT = get_compile_time_arg_val(1);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(2);  // divides WT
    constexpr auto x_args = TensorAccessorArgs<3>();

    const uint32_t page = get_local_cb_interface(cb_x).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);

    Noc noc;
    CircularBuffer cbx(cb_x);
    for (uint32_t r = start; r < start + count; ++r) {
        for (uint32_t k = 0; k < WT; k += BLOCK) {
            cbx.reserve_back(BLOCK);
            for (uint32_t b = 0; b < BLOCK; ++b) {
                noc.async_read(s_x, cbx, page, {.page_id = r * WT + k + b}, {.offset_bytes = b * page});
            }
            noc.async_read_barrier();
            cbx.push_back(BLOCK);
        }
    }
}
