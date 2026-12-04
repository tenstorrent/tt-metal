// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a69 "pmn": per row-tile unit r, the Ct output tiles (page r * Ct + c), WB per write barrier.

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
    const uint32_t num_units = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_unit = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t WB = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    static_assert(Ct % WB == 0, "WB must divide Ct");

    const uint32_t out_page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_out = TensorAccessor(out_args, out_addr);

    Noc noc;
    CircularBuffer cbo(cb_out);
    for (uint32_t r = start_unit; r < start_unit + num_units; ++r) {
        for (uint32_t c0 = 0; c0 < Ct; c0 += WB) {
            cbo.wait_front(WB);
            for (uint32_t b = 0; b < WB; ++b) {
                noc.async_write(cbo, s_out, out_page, {.offset_bytes = b * out_page}, {.page_id = r * Ct + c0 + b});
            }
            noc.async_write_barrier();
            cbo.pop_front(WB);
        }
    }
}
