// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 refiner residual add + row sum of squares (rf_kernels.add_sumsq, a45): per row-tile r of this core, the WT
// h tiles (pages r * WT + k, in blocks of BLOCK), then the row's ss tile (page r).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_h = get_compile_time_arg_val(0);
    constexpr uint32_t cb_s = get_compile_time_arg_val(1);
    constexpr uint32_t WT = get_compile_time_arg_val(2);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(3);
    constexpr auto h_args = TensorAccessorArgs<4>();
    constexpr auto s_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    const uint32_t hp = get_local_cb_interface(cb_h).fifo_page_size;
    const uint32_t sp = get_local_cb_interface(cb_s).fifo_page_size;
    const auto s_h = TensorAccessor(h_args, h_addr);
    const auto s_s = TensorAccessor(s_args, s_addr);

    Noc noc;
    CircularBuffer cbh(cb_h), cbs(cb_s);
    for (uint32_t r = start; r < start + count; ++r) {
        for (uint32_t k = 0; k < WT; k += BLOCK) {
            cbh.wait_front(BLOCK);
            for (uint32_t b = 0; b < BLOCK; ++b) {
                noc.async_write(cbh, s_h, hp, {.offset_bytes = b * hp}, {.page_id = r * WT + k + b});
            }
            noc.async_write_barrier();
            cbh.pop_front(BLOCK);
        }
        cbs.wait_front(1);
        noc.async_write(cbs, s_s, sp, {.offset_bytes = 0}, {.page_id = r});
        noc.async_write_barrier();
        cbs.pop_front(1);
    }
}
