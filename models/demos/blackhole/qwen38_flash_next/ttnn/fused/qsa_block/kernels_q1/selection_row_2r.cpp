// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// selection_row (data movement only, one core per 256-column slice; the last slice also takes the 32 sentinel
// columns): sparse[i] = (((ids[i >> 2] << 2) + offsets[r][i]) & keep[i]) | fill[i] for i < 2048, (sentinel[i - 2048] &
// keep[i]) | fill[i] after, per row r.  uint32 ROW_MAJOR rows: ids [rows, 512], offsets [1, 2048] (one row for every
// row: the decode step) or [>= rows, 2048] (row r for row r: the lanes, row u = offsets + lane u's KV region start),
// sentinel [1, 32], keep / fill [>= rows, 2080] (rows 0 .. rows-1 read), out [rows, 2080].  CB 0: scratch (one 8 KB
// page).
// Compile-time args: TensorAccessorArgs ids, offsets, sentinel, keep, fill, out (+ page table under PAGED).
// Runtime args: 0-5 those addresses, 6 rows, 7 slice, 8 offset rows (1 or >= rows), 9 row_first, 10 row_step (this
// core's rows: row_first, row_first + row_step, ... below rows; the lanes spread their rows over row groups of cores).
// QWEN38_QSA_SELROW2 form (this file; the same source is built for the reader RISC with SEL2_HALF 0 and for the writer
// RISC with SEL2_HALF 1, on the same runtime args and the same core grid): each RISC computes and writes one half of
// the core's columns (local columns [0, 128) and [128, cols)) of every row; the values are the ones above, byte for
// byte. Each RISC has its own L1 region of SEL2_STRIDE bytes in CB 0 (2 * SEL2_STRIDE in all).  The sentinel columns
// (the last slice's local columns 256 ..) belong to half 1. PAGED (compile-time define; the unpaged program is
// unchanged): the finished value v of each non-sentinel column (0xFFFFFFFF stays) is a lane-local token index and
// becomes pt[r][v >> shift] * bs + (v & (bs - 1)), pt = the int32 ROW_MAJOR page table [1, 1, 32, max_blocks] (row r =
// output row r).  Extra runtime args: 11 page table address, 12 shift, 13 bs, 14 max_blocks.  The CB holds the row
// after the scratch (64-byte aligned).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef SEL2_HALF
#error "selection_row_2r.cpp needs SEL2_HALF (0 or 1) and SEL2_STRIDE"
#endif

void kernel_main() {
    const uint32_t ids_addr = get_arg_val<uint32_t>(0);
    const uint32_t offsets_addr = get_arg_val<uint32_t>(1);
    const uint32_t sentinel_addr = get_arg_val<uint32_t>(2);
    const uint32_t keep_addr = get_arg_val<uint32_t>(3);
    const uint32_t fill_addr = get_arg_val<uint32_t>(4);
    const uint32_t out_addr = get_arg_val<uint32_t>(5);
    const uint32_t rows = get_arg_val<uint32_t>(6);
    const uint32_t slice = get_arg_val<uint32_t>(7);
    const uint32_t offset_rows = get_arg_val<uint32_t>(8);
    const uint32_t row_first = get_arg_val<uint32_t>(9);
    const uint32_t row_step = get_arg_val<uint32_t>(10);
    constexpr uint32_t slice_columns = 256, slice_ids = slice_columns / 4, sentinel_columns = 32, last_slice = 7,
                       expanded_columns = 2048;
    constexpr uint32_t cb_scratch = 0;
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto offsets_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto sentinel_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto keep_args = TensorAccessorArgs<sentinel_args.next_compile_time_args_offset()>();
    constexpr auto fill_args = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<fill_args.next_compile_time_args_offset()>();
#ifdef PAGED
    constexpr auto page_table_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const uint32_t page_table_addr = get_arg_val<uint32_t>(11);
    const uint32_t shift = get_arg_val<uint32_t>(12);
    const uint32_t block_size = get_arg_val<uint32_t>(13);
    const uint32_t max_blocks = get_arg_val<uint32_t>(14);
    const auto page_table = TensorAccessor(page_table_args, page_table_addr);
#endif
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto offsets = TensorAccessor(offsets_args, offsets_addr);
    const auto sentinel = TensorAccessor(sentinel_args, sentinel_addr);
    const auto keep = TensorAccessor(keep_args, keep_addr);
    const auto fill = TensorAccessor(fill_args, fill_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;

    const uint32_t columns = slice_columns + (slice == last_slice ? sentinel_columns : 0);
    const uint32_t first_column = slice * slice_columns;
    constexpr uint32_t half_columns = slice_columns / 2;
    const uint32_t lo = SEL2_HALF ? half_columns : 0;  // this RISC's local columns [lo, hi)
    const uint32_t hi = SEL2_HALF ? columns : half_columns;
    const uint32_t main_hi =
        hi < slice_columns ? hi : slice_columns;  // the expanded (non-sentinel) columns of [lo, hi)
    CircularBuffer(cb_scratch).reserve_back(1);
    // cb_scratch is reserved once and never pushed: this RISC's region at a fixed offset, the rows' inputs and the
    // output row at fixed offsets of it
    const uint32_t l1 = CircularBuffer(cb_scratch).get_write_ptr() + SEL2_HALF * SEL2_STRIDE;
    const CoreLocalMem<volatile uint32_t> ids_l1(l1);
    const CoreLocalMem<volatile uint32_t> offsets_l1(l1 + 256);
    const CoreLocalMem<volatile uint32_t> sentinel_l1(l1 + 256 + 1024);
    const CoreLocalMem<volatile uint32_t> keep_l1(l1 + 256 + 1024 + 128);
    const CoreLocalMem<volatile uint32_t> fill_l1(l1 + 256 + 1024 + 128 + 1152);
    const CoreLocalMem<volatile uint32_t> out_l1(l1 + 256 + 1024 + 128 + 2 * 1152);
    // the same L1 regions as the DMA targets / sources of the NoC calls
    const CoreLocalMem<uint32_t> ids_dst(l1 + lo);
    const CoreLocalMem<uint32_t> offsets_dst(l1 + 256 + lo * 4);
    const CoreLocalMem<uint32_t> sentinel_dst(l1 + 256 + 1024);
    const CoreLocalMem<uint32_t> keep_dst(l1 + 256 + 1024 + 128 + lo * 4);
    const CoreLocalMem<uint32_t> fill_dst(l1 + 256 + 1024 + 128 + 1152 + lo * 4);
    const CoreLocalMem<uint32_t> out_src(l1 + 256 + 1024 + 128 + 2 * 1152 + lo * 4);
#ifdef PAGED
    const uint32_t page_table_buf = (l1 + 256 + 1024 + 128 + 3 * 1152 + 63) & ~63u;
    const CoreLocalMem<volatile uint32_t> page_table_l1(page_table_buf);
    const CoreLocalMem<uint32_t> page_table_dst(page_table_buf);
#endif
    if (offset_rows == 1) {
        noc.async_read(
            offsets, offsets_dst, (main_hi - lo) * 4, {.page_id = 0, .offset_bytes = (first_column + lo) * 4}, {});
    }
    if (slice == last_slice && SEL2_HALF) {
        noc.async_read(sentinel, sentinel_dst, sentinel_columns * 4, {.page_id = 0, .offset_bytes = 0}, {});
    }
#ifdef QSA_LIVE
    // QSA_LIVE (runtime arg 11 = live rows; unpaged): the rows >= live are written as a one-token row (id 0, the other
    // slots masked), first, from the scratch; then the loop below runs the live rows only.
    const uint32_t live = get_arg_val<uint32_t>(11);
    bool any_dead = false;
    for (uint32_t r = row_first; r < rows; r += row_step) {
        any_dead |= r >= live;
    }
    if (any_dead) {
        invalidate_l1_cache();
        for (uint32_t i = lo; i < hi; ++i) {
            out_l1[i] = 0xFFFFFFFFu;
        }
        if (slice == 0 && lo == 0) {
            out_l1[0] = 0;
        }
        for (uint32_t r = row_first; r < rows; r += row_step) {
            if (r >= live) {
                noc.async_write(
                    out_src, out, (hi - lo) * 4, {}, {.page_id = r, .offset_bytes = (first_column + lo) * 4});
            }
        }
        noc.async_write_barrier();
    }
#endif
    for (uint32_t r = row_first; r < rows; r += row_step) {
#ifdef QSA_LIVE
        if (r >= live) {
            continue;
        }
#endif
        if (offset_rows != 1) {
            noc.async_read(  // row r's offsets (the lanes)
                offsets,
                offsets_dst,
                (main_hi - lo) * 4,
                {.page_id = r, .offset_bytes = (first_column + lo) * 4},
                {});
        }
        noc.async_read(  // ids lo/4 .. main_hi/4
            ids,
            ids_dst,
            main_hi - lo,
            {.page_id = r, .offset_bytes = (slice * slice_ids + lo / 4) * 4},
            {});
        noc.async_read(keep, keep_dst, (hi - lo) * 4, {.page_id = r, .offset_bytes = (first_column + lo) * 4}, {});
        noc.async_read(fill, fill_dst, (hi - lo) * 4, {.page_id = r, .offset_bytes = (first_column + lo) * 4}, {});
#ifdef PAGED
        noc.async_read(
            page_table, page_table_dst, max_blocks * 4, {.page_id = r, .offset_bytes = 0}, {});  // lane r's pages
#endif
        noc.async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = lo; i < hi; ++i) {
            const uint32_t column = first_column + i;
            const uint32_t value = column < expanded_columns ? (ids_l1[i >> 2] << 2) + offsets_l1[i]
                                                             : sentinel_l1[column - expanded_columns];
            uint32_t v = (value & keep_l1[i]) | fill_l1[i];
#ifdef PAGED
            if (v != 0xFFFFFFFFu) {
                v = page_table_l1[v >> shift] * block_size + (v & (block_size - 1));
            }
#endif
            out_l1[i] = v;
        }
        noc.async_write(out_src, out, (hi - lo) * 4, {}, {.page_id = r, .offset_bytes = (first_column + lo) * 4});
        noc.async_write_barrier();
    }
}
