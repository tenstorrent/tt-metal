// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk writer (BRISC, NoC1) — block operation `store_block`.
//
// Drains cb_page_stage block by block and routes every page to the piece that owns it.
// Input page p = (o*A_d + i)*inner + c goes to piece k = i div T at output page
//   q = (o*Lt_k + (i - k*T))*inner + c,   Lt_k = T (k < P-1), Lt_{P-1} = lt_last.
// The cursor (o, i, j = i - k*T, c, k) is decoded once from start_page and then advanced
// by carry per page — no per-page division. It persists across blocks.
// Per block: one wait, block_extent page writes, ONE writes_flushed before the pop; one
// final write barrier per kernel (BB-03). Wait/pop use the nominal block_tiles quantum.
//
// Raw dataflow API: kernel_lib has no DRAM page-stream helper (op_design.md).
//
// CT args:     [0] cb_page_stage, [1] block_tiles, [2] inner, [3] A_d, [4] T, [5] P,
//              [6] lt_last, [7..] TensorAccessorArgs(piece_0) (shared by every piece)
// Common RT:   [0..P-1] piece base addresses
// Per-core RT: [0] start_page, [1] core_pages

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t inner = get_compile_time_arg_val(2);
    constexpr uint32_t A_d = get_compile_time_arg_val(3);
    constexpr uint32_t T = get_compile_time_arg_val(4);
    constexpr uint32_t P = get_compile_time_arg_val(5);
    constexpr uint32_t lt_last = get_compile_time_arg_val(6);
    constexpr auto out_args = TensorAccessorArgs<7>();

    const uint32_t start_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);

    const uint32_t page_size = get_tile_size(cb_page_stage);

    // ---- cursor init (one div/mod per kernel) ----
    constexpr uint32_t slab = A_d * inner;
    uint32_t o = start_page / slab;
    const uint32_t rem = start_page - o * slab;
    uint32_t i = rem / inner;
    uint32_t c = rem - i * inner;
    uint32_t k = i / T;
    uint32_t j = i - k * T;
    uint32_t lt_k = (k < P - 1) ? T : lt_last;
    uint32_t piece_addr = get_common_arg_val<uint32_t>(k);

    const uint32_t num_blocks = (core_pages + block_tiles - 1) / block_tiles;
    uint32_t left = core_pages;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent = left < block_tiles ? left : block_tiles;
        cb_wait_front(cb_page_stage, block_tiles);
        uint32_t l1_addr = get_read_ptr(cb_page_stage);
        for (uint32_t n = 0; n < block_extent; ++n) {
            {
                const auto piece_accessor = TensorAccessor(out_args, piece_addr, page_size);
                const uint32_t q = (o * lt_k + j) * inner + c;
                noc_async_write_page(q, piece_accessor, l1_addr);
            }
            l1_addr += page_size;
            // advance the cursor by one input page
            if (++c == inner) {
                c = 0;
                ++j;
                if (++i == A_d) {
                    i = 0;
                    j = 0;
                    k = 0;
                    ++o;
                    lt_k = (P > 1) ? T : lt_last;
                    piece_addr = get_common_arg_val<uint32_t>(0);
                } else if (j == T && k < P - 1) {
                    j = 0;
                    ++k;
                    lt_k = (k < P - 1) ? T : lt_last;
                    piece_addr = get_common_arg_val<uint32_t>(k);
                }
            }
        }
        // Source L1 must be read out before the slot is handed back to the reader.
        noc_async_writes_flushed();
        cb_pop_front(cb_page_stage, block_tiles);
        left -= block_extent;
    }
    noc_async_write_barrier();
}
