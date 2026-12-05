// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split writer (BRISC, NoC1) — block operation `store_block`.
//
// Drains cb_page_stage block by block and sends every page to the piece that owns it.
// The destination (k, q) of each input page p = (o*A_d + i)*inner + r is tracked by a
// carry cursor (o, i, j, k, r) initialised once from p_begin — no per-page division:
//   k = i div T, j = i mod T, q = (o*Lt_k + j)*inner + r,
//   Lt_k = T (k < K-1), Lt_{K-1} = lt_last.
//
// Raw dataflow API: kernel_lib has no DRAM page-stream helper (op_design.md).
//
// CT args:  [0] cb_page_stage, [1] block_tiles, [2] A_d, [3] inner, [4] T, [5] K,
//           [6] lt_last, [7..] TensorAccessorArgs(out_0) (shared by every piece)
// Common RT: [0..K-1] piece base addresses
// Per-core RT: [0] p_begin, [1] num_pages

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t A_d = get_compile_time_arg_val(2);
    constexpr uint32_t inner = get_compile_time_arg_val(3);
    constexpr uint32_t T = get_compile_time_arg_val(4);
    constexpr uint32_t K = get_compile_time_arg_val(5);
    constexpr uint32_t lt_last = get_compile_time_arg_val(6);
    constexpr auto out_args = TensorAccessorArgs<7>();

    const uint32_t p_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);

    const uint32_t page_size = get_tile_size(cb_page_stage);

    // Cursor init (divisions once per kernel).
    constexpr uint32_t slab = A_d * inner;
    uint32_t o = p_begin / slab;
    const uint32_t rem = p_begin - o * slab;
    uint32_t i = rem / inner;
    uint32_t r = rem - i * inner;
    uint32_t k = i / T;
    uint32_t j = i - k * T;
    uint32_t lt_k = (k < K - 1) ? T : lt_last;
    uint32_t piece_addr = get_common_arg_val<uint32_t>(k);

    uint32_t pages_left = num_pages;
    while (pages_left > 0) {
        const uint32_t this_block_pages = pages_left < block_tiles ? pages_left : block_tiles;
        cb_wait_front(cb_page_stage, block_tiles);
        uint32_t l1_addr = get_read_ptr(cb_page_stage);
        for (uint32_t n = 0; n < this_block_pages; ++n) {
            {
                const auto piece_accessor = TensorAccessor(out_args, piece_addr, page_size);
                const uint32_t q = (o * lt_k + j) * inner + r;
                noc_async_write_page(q, piece_accessor, l1_addr);
            }
            l1_addr += page_size;
            // Advance the carry cursor.
            if (++r == inner) {
                r = 0;
                ++j;
                if (++i == A_d) {
                    i = 0;
                    j = 0;
                    k = 0;
                    ++o;
                    lt_k = (K > 1) ? T : lt_last;
                    piece_addr = get_common_arg_val<uint32_t>(0);
                } else if (j == T) {
                    j = 0;
                    ++k;
                    lt_k = (k < K - 1) ? T : lt_last;
                    piece_addr = get_common_arg_val<uint32_t>(k);
                }
            }
        }
        // Source L1 must be read out before the slot is handed back to the reader.
        noc_async_writes_flushed();
        cb_pop_front(cb_page_stage, block_tiles);
        pages_left -= this_block_pages;
    }
    noc_async_write_barrier();
}
