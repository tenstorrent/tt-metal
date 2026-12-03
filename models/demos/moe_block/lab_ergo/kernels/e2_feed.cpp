// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E2 feed (one core). L1 mode: the row / weight CBs are backed by sharded L1 tensors holding K rows (K weight tiles);
// a reserve + push without writing cycles the CB over them, so R rows stream with no data movement (the compute is
// timed alone). DRAM mode: each row's NT pages read from a DRAM interleaved tensor (row r % Kd) into the (non-backed)
// row CB. G_MODE 0: no g; 1: the g table is resident (pushed once, E x NT tiles); 2: g streamed from DRAM per row
// (expert r % E, NT pages). Blocks (the down-core variant D) use the same feed with NT = 8 tiles a block.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_row = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t R = get_compile_time_arg_val(4);
    constexpr uint32_t DRAM_ROWS = get_compile_time_arg_val(5);
    constexpr uint32_t G_MODE = get_compile_time_arg_val(6);
    constexpr uint32_t E = get_compile_time_arg_val(7);
    constexpr uint32_t KD = get_compile_time_arg_val(8);
    constexpr uint32_t HAS_W = get_compile_time_arg_val(9);
    constexpr auto row_args = TensorAccessorArgs<10>();
    constexpr auto g_args = TensorAccessorArgs<row_args.next_compile_time_args_offset()>();
    const uint32_t row_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const auto rows = TensorAccessor(row_args, row_addr);
    const auto gs = TensorAccessor(g_args, g_addr);
    const uint32_t row_page = get_local_cb_interface(cb_row).fifo_page_size;
    const uint32_t g_page = get_local_cb_interface(cb_g).fifo_page_size;

    if constexpr (G_MODE == 1) {
        cb_reserve_back(cb_g, E * NT);
        cb_push_back(cb_g, E * NT);
    }
    for (uint32_t r = 0; r < R; ++r) {
        cb_reserve_back(cb_row, NT);
        if constexpr (DRAM_ROWS) {
            uint32_t l1 = get_write_ptr(cb_row);
            const uint32_t p0 = (r % KD) * NT;
            for (uint32_t j = 0; j < NT; ++j) {
                noc_async_read_page(p0 + j, rows, l1);
                l1 += row_page;
            }
        }
        if constexpr (G_MODE == 2) {
            cb_reserve_back(cb_g, NT);
            uint32_t l1 = get_write_ptr(cb_g);
            const uint32_t p0 = (r % E) * NT;
            for (uint32_t j = 0; j < NT; ++j) {
                noc_async_read_page(p0 + j, gs, l1);
                l1 += g_page;
            }
        }
        if constexpr (DRAM_ROWS || G_MODE == 2) {
            noc_async_read_barrier();
        }
        cb_push_back(cb_row, NT);
        if constexpr (G_MODE == 2) {
            cb_push_back(cb_g, NT);
        }
        if constexpr (HAS_W) {
            cb_reserve_back(cb_w, 1);
            cb_push_back(cb_w, 1);
        }
    }
}
