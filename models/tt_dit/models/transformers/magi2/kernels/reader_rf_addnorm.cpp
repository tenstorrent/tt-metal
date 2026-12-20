// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 refiner residual add + RMS norm over TP (rf_kernels.add_norm), worker reader: first the norm weight's row 0
// of each column tile (CB_W, WT tiles for the whole launch; the compute kernel broadcasts it over the rows), then per
// row-tile r of this core the WT tiles of x (fp32) and d (bf16; D_SPLIT: two row parts, split_pages.hpp) in blocks
// of BLOCK, as reader_rf_addss.cpp.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "split_pages.hpp"
#include "work_split.hpp"

#ifndef D_SPLIT
#define D_SPLIT 0
#endif

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t d_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t d1_addr = get_common_arg_val<uint32_t>(3);
    const auto [start, count] = core_work();

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_d = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t WT = get_compile_time_arg_val(3);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(4);  // divides WT
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto d_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();

    const uint32_t xp = get_local_cb_interface(cb_x).fifo_page_size;
    const uint32_t dp = get_local_cb_interface(cb_d).fifo_page_size;
    const uint32_t wp = get_local_cb_interface(cb_w).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_d = TensorAccessor(d_args, d_addr);
    const auto s_d1 = TensorAccessor(d_args, D_SPLIT ? d1_addr : d_addr);
    const auto s_w = TensorAccessor(w_args, w_addr);

    Noc noc;
    CircularBuffer cbx(cb_x), cbd(cb_d), cbw(cb_w);
    if (count == 0) {
        return;
    }
    // row 0 of the weight tile: row 0 of faces 0 and 1 (64 bytes each), as reader_norm_apply.cpp
    cbw.reserve_back(WT);
    const uint32_t w_dst = get_write_ptr(cb_w);
    for (uint32_t c = 0; c < WT; ++c) {
        noc_async_read(s_w.get_noc_addr(c, 0), w_dst + c * wp, 64);
        noc_async_read(s_w.get_noc_addr(c, 1024), w_dst + c * wp + 1024, 64);
    }
    noc_async_read_barrier();
    cbw.push_back(WT);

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
