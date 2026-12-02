// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC statistics, finish (mhc_stats.py): per row tile r of this core (the column-major deal of MHC_TOTAL row
// tiles), the NQ chunks' U = 1 + WT fp32 partial tiles, chunk by chunk (pages (r * NQ + q) * U + i).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t part_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t NQ = get_compile_time_arg_val(1);
    constexpr uint32_t U = get_compile_time_arg_val(2);
    constexpr auto p_args = TensorAccessorArgs<3>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb_p).fifo_page_size;
    const auto s_p = TensorAccessor(p_args, part_addr);
    Noc noc;
    CircularBuffer cbp(cb_p);
    for (uint32_t r = start; r < start + count; ++r) {
        for (uint32_t q = 0; q < NQ; ++q) {
            cbp.reserve_back(U);
            for (uint32_t i = 0; i < U; ++i) {
                noc.async_read(s_p, cbp, page, {.page_id = (r * NQ + q) * U + i}, {.offset_bytes = i * page});
            }
            noc.async_read_barrier();
            cbp.push_back(U);
        }
    }
}
