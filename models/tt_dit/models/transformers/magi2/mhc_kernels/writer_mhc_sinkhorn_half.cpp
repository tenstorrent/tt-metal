// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC Sinkhorn, a36 "skq" (half token-tiles): unit u's result sits in faces 0 / 1 of the CB page (rows 0-15);
// written to faces 2 * (u % 2) and 2 * (u % 2) + 1 of output page u / 2 (rows 16 * (u % 2) ... + 15).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
#ifndef MHC_CORE_OFF
#define MHC_CORE_OFF 0
#endif
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y() - MHC_CORE_OFF;
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const uint32_t out_page = get_local_cb_interface(cb_out).fifo_page_size;
    const uint32_t half = out_page / 2;  // two faces
    const auto s_out = TensorAccessor(out_args, out_addr);

    CircularBuffer cbo(cb_out);
    for (uint32_t u = start; u < start + count; ++u) {
        cbo.wait_front(1);
        noc_async_write(get_read_ptr(cb_out), s_out.get_noc_addr(u >> 1, (u & 1) * half), half);
        noc_async_write_barrier();
        cbo.pop_front(1);
    }
}
