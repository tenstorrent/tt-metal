// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// R3 ablation reader (same CT/RT layout as g6_triu_reader.cpp). G6_ABL_MODE:
//   0 empty | 1 read every tile of the core list, one barrier, push (memcpy chain)
//   2 empty (writer-only zero writes) | 3 read every tile, barrier, no push (read floor)
//   5 writer-only zero writes, bank-staggered start | 6 = 5 split across both RISCs/NoCs
//   7 memcpy chain with bank-staggered start (reads and writes)
//   8 reader-only memcpy, per-tile trid retirement | 9 = 8 with one drain-all read barrier
//   4 read every tile, per-tile trid barrier + push (per-tile hand-off memcpy)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(6);
    constexpr auto input_args = TensorAccessorArgs<11>();
    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t core_tiles = get_arg_val<uint32_t>(1);
    const auto acc = TensorAccessor(input_args, input_addr, page_bytes);
#if G6_ABL_MODE == 1 || G6_ABL_MODE == 3
    cb_reserve_back(cb_in, block_tiles);
    uint32_t a = get_write_ptr(cb_in);
    for (uint32_t s = 0; s < core_tiles; ++s) {
        noc_async_read_tile(first_tile + s, acc, a + s * page_bytes);
    }
    noc_async_read_barrier();
#if G6_ABL_MODE == 1
    cb_push_back(cb_in, block_tiles);
#endif
#elif G6_ABL_MODE == 6
    // reader writes even s of the rotated walk on NoC0 from its own zero page
    constexpr uint32_t cb_zero_r = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    const auto oacc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(2), page_bytes);
    dataflow_kernel_lib::prepare_zero_tile<cb_zero_r>();
    cb_wait_front(cb_zero_r, 1);
    uint32_t z = get_read_ptr(cb_zero_r);
    const uint32_t r = (first_tile / G6_NB) % core_tiles;
    for (uint32_t i = 0; i < core_tiles; ++i) {
        uint32_t s = i + r;
        if (s >= core_tiles) {
            s -= core_tiles;
        }
        if (!(s & 1)) {
            noc_async_write_tile(first_tile + s, oacc, z);
        }
    }
    noc_async_write_barrier();
#elif G6_ABL_MODE == 7
    cb_reserve_back(cb_in, block_tiles);
    uint32_t a = get_write_ptr(cb_in);
    const uint32_t r = (first_tile / G6_NB) % core_tiles;
    for (uint32_t i = 0; i < core_tiles; ++i) {
        uint32_t s = i + r;
        if (s >= core_tiles) {
            s -= core_tiles;
        }
        noc_async_read_tile(first_tile + s, acc, a + s * page_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, block_tiles);
#elif G6_ABL_MODE == 8 || G6_ABL_MODE == 9
    // per-tile trid retirement, reader writes each tile itself on NoC0 as it lands (no hand-off);
    // mode 9 = same with ONE drain-all barrier (the R2 reader-share shape) for an A/B
    constexpr auto out_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    const auto oacc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(2), page_bytes);
    cb_reserve_back(cb_in, block_tiles);
    uint32_t a = get_write_ptr(cb_in);
    for (uint32_t s = 0; s < core_tiles; ++s) {
        if (G6_ABL_MODE == 8) {
            noc_async_read_set_trid(s + 1);
        }
        noc_async_read_tile(first_tile + s, acc, a + s * page_bytes);
    }
    if (G6_ABL_MODE == 9) {
        noc_async_read_barrier();
    }
    for (uint32_t s = 0; s < core_tiles; ++s) {
        if (G6_ABL_MODE == 8) {
            noc_async_read_barrier_with_trid(s + 1);
        }
        noc_async_write_tile(first_tile + s, oacc, a + s * page_bytes);
    }
    if (G6_ABL_MODE == 8) {
        noc_async_read_set_trid(0);
    }
    noc_async_write_barrier();
#elif G6_ABL_MODE == 4
    cb_reserve_back(cb_in, block_tiles);
    uint32_t a = get_write_ptr(cb_in);
    for (uint32_t s = 0; s < core_tiles; ++s) {
        noc_async_read_set_trid(s + 1);
        noc_async_read_tile(first_tile + s, acc, a + s * page_bytes);
    }
    for (uint32_t s = 0; s < core_tiles; ++s) {
        noc_async_read_barrier_with_trid(s + 1);
        cb_push_back(cb_in, 1);
    }
    noc_async_read_set_trid(0);
#endif
}
