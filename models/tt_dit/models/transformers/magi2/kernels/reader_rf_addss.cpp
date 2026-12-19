// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 refiner residual add + row sum of squares (rf_kernels.add_sumsq): per row-tile r of this core, the WT
// tiles of x (fp32) and d (bf16) of row r (pages r * WT + k) in blocks of BLOCK. D_SPLIT: d in two row parts, pages
// from D_SPLIT on in the second (common arg 2; split_pages.hpp).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "split_pages.hpp"

#ifndef D_SPLIT
#define D_SPLIT 0
#endif

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t d_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_d = get_compile_time_arg_val(1);
    constexpr uint32_t WT = get_compile_time_arg_val(2);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(3);  // divides WT
    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto d_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t xp = get_local_cb_interface(cb_x).fifo_page_size;
    const uint32_t dp = get_local_cb_interface(cb_d).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_d = TensorAccessor(d_args, d_addr);
    const auto s_d1 = TensorAccessor(d_args, D_SPLIT ? get_common_arg_val<uint32_t>(2) : d_addr);

    Noc noc;
    CircularBuffer cbx(cb_x), cbd(cb_d);
    for (uint32_t r = start; r < start + count; ++r) {
        for (uint32_t k = 0; k < WT; k += BLOCK) {
            cbx.reserve_back(BLOCK);
            cbd.reserve_back(BLOCK);
            for (uint32_t b = 0; b < BLOCK; ++b) {
                noc.async_read(s_x, cbx, xp, {.page_id = r * WT + k + b}, {.offset_bytes = b * xp});
                uint32_t dpage = r * WT + k + b;
                const auto& sd = split_part<D_SPLIT>(s_d, s_d1, dpage);
                noc.async_read(sd, cbd, dp, {.page_id = dpage}, {.offset_bytes = b * dp});
            }
            noc.async_read_barrier();
            cbx.push_back(BLOCK);
            cbd.push_back(BLOCK);
        }
    }
}
