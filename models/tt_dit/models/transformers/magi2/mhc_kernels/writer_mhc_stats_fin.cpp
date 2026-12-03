// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC statistics, finish (mhc_stats.py): per row tile r, tile 0 to the sum of squares [R, 1] (page r), tiles
// 1..WT to the projection [R, WT tiles] (pages r * WT + w).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t ss_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t WT = get_compile_time_arg_val(1);
    constexpr auto ss_args = TensorAccessorArgs<2>();
    constexpr auto p_args = TensorAccessorArgs<ss_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_ss = TensorAccessor(ss_args, ss_addr);
    const auto s_p = TensorAccessor(p_args, p_addr);
    Noc noc;
    CircularBuffer cbo(cb_out);
    for (uint32_t r = start; r < start + count; ++r) {
        cbo.wait_front(1 + WT);
#ifdef MHC_FIN_PARTIAL
        // the 1 + WT unfolded tiles to one [R, (1 + WT) tiles] partial (pages r * (1 + WT) + i), the layout of one
        // chunk of the stats kernels' partials (gathered over TP, then finished with NQ = tp)
        (void)s_ss;
        for (uint32_t i = 0; i < 1 + WT; ++i) {
            noc.async_write(cbo, s_p, page, {.offset_bytes = i * page}, {.page_id = r * (1 + WT) + i});
        }
#else
        noc.async_write(cbo, s_ss, page, {.offset_bytes = 0}, {.page_id = r});
        for (uint32_t w = 0; w < WT; ++w) {
            noc.async_write(cbo, s_p, page, {.offset_bytes = (1 + w) * page}, {.page_id = r * WT + w});
        }
#endif
        noc.async_write_barrier();
        cbo.pop_front(1 + WT);
    }
}
