// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk writer, regime "row_split" (ROW_MAJOR input cut along its last dim) — `store_rows`.
//
// The reader (g6_chunk_reader.cpp, unchanged) stages block_rows whole input rows per CB push;
// a row is n_pin input pages of pw_in elements (n_pin = 1 unless x is width/block sharded),
// each page at in_stride bytes in L1. For every staged row this kernel cuts the row into the
// P pieces' row segments [k*S, k*S + L_k) and writes each segment as the piece's page(s):
// piece k's row is np_k pages of pw_k elements (np_k = 1 unless the pieces are width/block
// sharded), output page id = row * np_k + j.
//
// A segment whose source is one input page at a 16-byte-aligned L1 offset is written straight
// from the CB. Any other segment (misaligned offset, or spanning input pages) is first
// gathered into a writer-owned scratch slot by a local L1 copy (`l1_copy`); the scratch ring
// (n_scratch slots of scratch_stride bytes) is flushed before a slot is reused.
// Per block: one wait, the writes, ONE writes_flushed before the pop; one final barrier.
//
// Route mode (cut_last = 0, Refinement 2b): x cut on a dim d < rank-1 whose pieces page their
// rows differently from x (an ND-sharded x re-derives the pieces' shard width). Each staged row
// is ONE segment [0, W) of one piece: row r = (o*A_d + i)*inner + c (row grid around the cut dim)
// goes to piece k = min(i div S, P-1) at row (o*L_k + i - k*S)*inner + c.
//
// CT args:  [0] cb_page_stage [1] cb_scratch [2] block_rows [3] n_pin [4] pw_in [5] es
//           [6] in_stride [7] S [8] P [9] L_last [10] pw_main [11] np_main [12] pw_last
//           [13] np_last [14] out_page_main [15] out_page_last [16] n_scratch [17] scratch_stride
//           [18] cut_last [19] route_A_d [20] route_inner [21] row width W (route mode)
//           [22..] TensorAccessorArgs(piece_0), then TensorAccessorArgs(piece_{P-1})
// Common RT: [0..P-1] piece base addresses
// Per-core RT: [0] start_row [1] num_rows

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_chunk_copy_util.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(1);
    constexpr uint32_t block_rows = get_compile_time_arg_val(2);
    constexpr uint32_t n_pin = get_compile_time_arg_val(3);
    constexpr uint32_t pw_in = get_compile_time_arg_val(4);
    constexpr uint32_t es = get_compile_time_arg_val(5);
    constexpr uint32_t in_stride = get_compile_time_arg_val(6);
    constexpr uint32_t S = get_compile_time_arg_val(7);
    constexpr uint32_t P = get_compile_time_arg_val(8);
    constexpr uint32_t L_last = get_compile_time_arg_val(9);
    constexpr uint32_t pw_main = get_compile_time_arg_val(10);
    constexpr uint32_t np_main = get_compile_time_arg_val(11);
    constexpr uint32_t pw_last = get_compile_time_arg_val(12);
    constexpr uint32_t np_last = get_compile_time_arg_val(13);
    constexpr uint32_t out_page_main = get_compile_time_arg_val(14);
    constexpr uint32_t out_page_last = get_compile_time_arg_val(15);
    constexpr uint32_t n_scratch = get_compile_time_arg_val(16);
    constexpr uint32_t scratch_stride = get_compile_time_arg_val(17);
    constexpr bool cut_last = get_compile_time_arg_val(18) != 0;
    constexpr uint32_t route_A_d = get_compile_time_arg_val(19);
    constexpr uint32_t route_inner = get_compile_time_arg_val(20);
    constexpr uint32_t W = get_compile_time_arg_val(21);
    constexpr auto main_args = TensorAccessorArgs<22>();
    constexpr auto last_args = TensorAccessorArgs<main_args.next_compile_time_args_offset()>();

    const uint32_t start_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    const uint32_t scratch_base = get_write_ptr(cb_scratch);
    uint32_t scratch_slot = 0;

    // Gather elements [e0, e0 + n) of the staged row at row_base into dst (local L1 copy). A
    // word-aligned dst takes word (funnel-shift) copies rounded up to 4 bytes — the overrun
    // stays inside the scratch slot, and a later run overwrites it.
    auto gather = [&](uint32_t dst, uint32_t row_base, uint32_t e0, uint32_t n) {
        while (n > 0) {
            const uint32_t j = e0 / pw_in;
            const uint32_t off = e0 - j * pw_in;
            const uint32_t run = (pw_in - off) < n ? (pw_in - off) : n;
            const uint32_t src = row_base + j * in_stride + off * es;
            if ((dst & 3u) == 0) {
                g6_chunk::l1_copy_round4(dst, src, run * es);
            } else {
                g6_chunk::l1_copy(dst, src, run * es);
            }
            dst += run * es;
            e0 += run;
            n -= run;
        }
    };

    auto write_segment = [&](uint32_t row_base, uint32_t e0, uint32_t n, uint64_t dst_noc) {
        const uint32_t j = e0 / pw_in;
        const uint32_t off = e0 - j * pw_in;
        if (off + n <= pw_in && ((off * es) & 15u) == 0) {
            noc_async_write(row_base + j * in_stride + off * es, dst_noc, n * es);
            return;
        }
        if (scratch_slot == n_scratch) {
            noc_async_writes_flushed();  // every scratch slot's write has left L1
            scratch_slot = 0;
        }
        const uint32_t dst = scratch_base + scratch_slot * scratch_stride;
        ++scratch_slot;
        gather(dst, row_base, e0, n);
        noc_async_write(dst, dst_noc, n * es);
    };

    // Row out_row of piece k <- elements [e_base, e_base + width) of the staged row.
    auto write_piece_row = [&](uint32_t row_base, uint32_t k, uint32_t out_row, uint32_t e_base, uint32_t width) {
        const uint32_t addr = get_common_arg_val<uint32_t>(k);
        if (k + 1 < P) {
            const auto acc = TensorAccessor(main_args, addr, out_page_main);
            for (uint32_t jo = 0; jo < np_main; ++jo) {
                const uint32_t e0 = jo * pw_main;
                const uint32_t n = (width - e0) < pw_main ? (width - e0) : pw_main;
                write_segment(row_base, e_base + e0, n, acc.get_noc_addr(out_row * np_main + jo));
            }
        } else {
            const auto acc = TensorAccessor(last_args, addr, out_page_last);
            for (uint32_t jo = 0; jo < np_last; ++jo) {
                const uint32_t e0 = jo * pw_last;
                const uint32_t n = (width - e0) < pw_last ? (width - e0) : pw_last;
                write_segment(row_base, e_base + e0, n, acc.get_noc_addr(out_row * np_last + jo));
            }
        }
    };

    const uint32_t num_blocks = (num_rows + block_rows - 1) / block_rows;
    uint32_t row = start_row;
    uint32_t left = num_rows;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const uint32_t extent = left < block_rows ? left : block_rows;
        cb_wait_front(cb_page_stage, block_rows * n_pin);
        const uint32_t l1_base = get_read_ptr(cb_page_stage);
        for (uint32_t r = 0; r < extent; ++r, ++row) {
            const uint32_t row_base = l1_base + r * n_pin * in_stride;
            if constexpr (cut_last) {
                for (uint32_t k = 0; k < P; ++k) {
                    write_piece_row(row_base, k, row, k * S, k + 1 < P ? S : L_last);
                }
            } else {
                constexpr uint32_t slab = route_A_d * route_inner;
                const uint32_t o = row / slab;
                const uint32_t rem = row - o * slab;
                const uint32_t i = rem / route_inner;
                const uint32_t c = rem - i * route_inner;
                uint32_t k = i / S;
                k = k < P - 1 ? k : P - 1;
                const uint32_t lt_k = k + 1 < P ? S : L_last;
                write_piece_row(row_base, k, (o * lt_k + (i - k * S)) * route_inner + c, 0, W);
            }
        }
        noc_async_writes_flushed();
        scratch_slot = 0;
        cb_pop_front(cb_page_stage, block_rows * n_pin);
        left -= extent;
    }
    noc_async_write_barrier();
}
