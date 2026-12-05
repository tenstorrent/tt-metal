// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// R3 ablation writer (same CT/RT layout as g6_triu_writer.cpp); see ablation_reader.cpp for modes.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_zero = get_compile_time_arg_val(1);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(6);
    constexpr auto out_args = TensorAccessorArgs<11>();
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t core_tiles = get_arg_val<uint32_t>(1);
    const auto acc = TensorAccessor(out_args, out_addr, page_bytes);
#if G6_ABL_MODE == 1
    cb_wait_front(cb_in, block_tiles);
    uint32_t a = get_read_ptr(cb_in);
    for (uint32_t s = 0; s < core_tiles; ++s) {
        noc_async_write_tile(first_tile + s, acc, a + s * page_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_in, block_tiles);
#elif G6_ABL_MODE == 4
    uint32_t a = get_read_ptr(cb_in);
    for (uint32_t s = 0; s < core_tiles; ++s) {
        cb_wait_front(cb_in, s + 1);
        noc_async_write_tile(first_tile + s, acc, a + s * page_bytes);
    }
    noc_async_write_barrier();
#elif G6_ABL_MODE == 5 || G6_ABL_MODE == 6
    // write-only, start rotated by r = (first_tile / NB) % core_tiles (bank stagger); mode 6: writer only odd s
    dataflow_kernel_lib::prepare_zero_tile<cb_zero>();
    cb_wait_front(cb_zero, 1);
    uint32_t z = get_read_ptr(cb_zero);
    const uint32_t r = (first_tile / G6_NB) % core_tiles;
    for (uint32_t i = 0; i < core_tiles; ++i) {
        uint32_t s = i + r;
        if (s >= core_tiles) {
            s -= core_tiles;
        }
        if (G6_ABL_MODE == 5 || (s & 1)) {
            noc_async_write_tile(first_tile + s, acc, z);
        }
    }
    noc_async_write_barrier();
#elif G6_ABL_MODE == 7
    cb_wait_front(cb_in, block_tiles);
    uint32_t a = get_read_ptr(cb_in);
    const uint32_t r = (first_tile / G6_NB) % core_tiles;
    for (uint32_t i = 0; i < core_tiles; ++i) {
        uint32_t s = i + r;
        if (s >= core_tiles) {
            s -= core_tiles;
        }
        noc_async_write_tile(first_tile + s, acc, a + s * page_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_in, block_tiles);
#elif G6_ABL_MODE == 2
    dataflow_kernel_lib::prepare_zero_tile<cb_zero>();
    cb_wait_front(cb_zero, 1);
    uint32_t z = get_read_ptr(cb_zero);
    for (uint32_t s = 0; s < core_tiles; ++s) {
        noc_async_write_tile(first_tile + s, acc, z);
    }
    noc_async_write_barrier();
#endif
}
