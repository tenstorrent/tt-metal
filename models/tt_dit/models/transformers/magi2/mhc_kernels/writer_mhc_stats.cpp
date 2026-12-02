// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC statistics (mhc_stats.py): per unit (row tile r, K chunk q) the 1 + WT fp32 partial tiles, to the
// partials tensor [R, NQ * (1 + WT) tiles] at pages r * NQ * (1 + WT) + q * (1 + WT) + i.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t NQ = get_compile_time_arg_val(1);
    constexpr uint32_t WT = get_compile_time_arg_val(2);
    constexpr uint32_t RT = get_compile_time_arg_val(3);
    constexpr uint32_t J = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();
    constexpr uint32_t U = 1 + WT;

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;
    const uint32_t page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_out = TensorAccessor(out_args, out_addr);

    Noc noc;
    CircularBuffer cbo(cb_out);
    for (uint32_t r = j; r < RT; r += J) {
        cbo.wait_front(U);
        for (uint32_t i = 0; i < U; ++i) {
            noc.async_write(cbo, s_out, page, {.offset_bytes = i * page}, {.page_id = (r * NQ + q) * U + i});
        }
        noc.async_write_barrier();
        cbo.pop_front(U);
    }
}
