// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 head split / merge (heads_kernel.py): writes this core's output tiles in order, BLOCK at a time.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb).fifo_page_size;
    const auto s_out = TensorAccessor(out_args, out_addr);
    Noc noc;
    CircularBuffer cbo(cb);
    for (uint32_t p0 = start; p0 < start + count; p0 += BLOCK) {
        const uint32_t nb = (start + count - p0) < BLOCK ? (start + count - p0) : BLOCK;
        cbo.wait_front(BLOCK);
        for (uint32_t b = 0; b < nb; ++b) {
            noc.async_write(cbo, s_out, page, {.offset_bytes = b * page}, {.page_id = p0 + b});
        }
        noc.async_write_barrier();
        cbo.pop_front(BLOCK);
    }
}
