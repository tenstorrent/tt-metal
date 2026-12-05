// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PROVENANCE: derived from qsa_block/kernels/selection_row.cpp (main 4ce3c493b43). Changes (B2-QSA, Qwen4 chip = 16
// live rows of 32 tile rows):
//   * rows outside [live_lo, live_hi) are DEAD lanes (keep = 0, so out = fill): their row is a plain fill -> out copy,
//   no per-element loop;
//   * the live loop is unrolled by 4 (one id per 4 output columns, the four offset / keep / fill words read back to
//   back);
//   * the slice's 256 columns are split over the core's two data-movement RISCs (runtime arg 13 = half: 0 = reader, 1 =
//   writer kernel, 128 columns
//     each; the sentinel columns (32 or 64) of the last slice go to half 1), each with its own 4 KB half of the 8 KB
//     scratch;
//   * runtime args 11, 12 = live_lo, live_hi.
// selection_row (data movement only, one core per 256-column slice; the last slice also takes the 32 sentinel columns):
// sparse[i] =
// (((ids[i >> 2] << 2) + offsets[r][i]) & keep[i]) | fill[i] for i < 2048, (sentinel[i - 2048] & keep[i]) | fill[i]
// after, per row r. uint32 ROW_MAJOR rows: ids [rows, 512], offsets [1, 2048] (shared by every row) or [>= rows, 2048],
// sentinel [1, 32], keep / fill [>= rows, 2080], out [rows, 2080]. CB 0 (cb_scratch): scratch (one 8 KB page).
// Compile-time args: TensorAccessorArgs ids, offsets, sentinel, keep, fill, out.
// Runtime args: 0-5 those addresses, 6 rows, 7 slice, 8 offset rows (1 or >= rows), 9 row_first, 10 row_step (this
// core's rows: row_first, row_first + row_step, ... below rows), 11 live_lo, 12 live_hi.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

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
    const uint32_t live_lo = get_arg_val<uint32_t>(11);
    const uint32_t live_hi = get_arg_val<uint32_t>(12);
    const uint32_t half = get_arg_val<uint32_t>(13);
    const uint32_t sentinel_columns = get_arg_val<uint32_t>(14);  // 32 (width 2080) or 64 (width 2112), <= 64
    constexpr uint32_t slice_columns = 128, slice_ids = slice_columns / 4, last_slice = 7, expanded_columns = 2048;
    constexpr uint32_t cb_scratch = 0;
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto offsets_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto sentinel_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto keep_args = TensorAccessorArgs<sentinel_args.next_compile_time_args_offset()>();
    constexpr auto fill_args = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<fill_args.next_compile_time_args_offset()>();
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto offsets = TensorAccessor(offsets_args, offsets_addr);
    const auto sentinel = TensorAccessor(sentinel_args, sentinel_addr);
    const auto keep = TensorAccessor(keep_args, keep_addr);
    const auto fill = TensorAccessor(fill_args, fill_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;

    const bool sentinels = slice == last_slice && half == 1;
    const uint32_t columns = slice_columns + (sentinels ? sentinel_columns : 0);
    const uint32_t first_column = (slice * 2 + half) * slice_columns;  // slice = 256 columns = 2 halves of 128
    CircularBuffer(cb_scratch).reserve_back(1);
    // cb_scratch is reserved once and never pushed: the rows' inputs and the output row at fixed offsets
    const uint32_t scratch_l1 = CircularBuffer(cb_scratch).get_write_ptr() + half * 4096;
    const CoreLocalMem<volatile uint32_t> ids_l1(scratch_l1);
    // layout: ids 128 B | offsets 512 | sentinel 256 | keep 768 | fill 768 | out 768 (< 4096)
    const CoreLocalMem<volatile uint32_t> offsets_l1(scratch_l1 + 128);
    const CoreLocalMem<volatile uint32_t> sentinel_l1(scratch_l1 + 640);
    const CoreLocalMem<volatile uint32_t> keep_l1(scratch_l1 + 896);
    const CoreLocalMem<volatile uint32_t> fill_l1(scratch_l1 + 1664);
    const CoreLocalMem<volatile uint32_t> out_l1(scratch_l1 + 2432);

    if (offset_rows == 1) {
        noc.async_read(offsets, offsets_l1, slice_columns * 4, {.page_id = 0, .offset_bytes = first_column * 4}, {});
    }
    if (sentinels) {
        noc.async_read(sentinel, sentinel_l1, sentinel_columns * 4, {.page_id = 0, .offset_bytes = 0}, {});
    }
    for (uint32_t r = row_first; r < rows; r += row_step) {
        if (r < live_lo || r >= live_hi) {  // dead lane: keep == 0, so the row is fill
            noc.async_read(fill, out_l1, columns * 4, {.page_id = r, .offset_bytes = first_column * 4}, {});
            noc.async_read_barrier();
            noc.async_write(out_l1, out, columns * 4, {}, {.page_id = r, .offset_bytes = first_column * 4});
            noc.async_write_barrier();
            continue;
        }
        if (offset_rows != 1) {
            noc.async_read(  // row r's offsets
                offsets,
                offsets_l1,
                slice_columns * 4,
                {.page_id = r, .offset_bytes = first_column * 4},
                {});
        }
        noc.async_read(
            ids, ids_l1, slice_ids * 4, {.page_id = r, .offset_bytes = (slice * 2 + half) * slice_ids * 4}, {});
        noc.async_read(keep, keep_l1, columns * 4, {.page_id = r, .offset_bytes = first_column * 4}, {});
        noc.async_read(fill, fill_l1, columns * 4, {.page_id = r, .offset_bytes = first_column * 4}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t j = 0; j < slice_ids; ++j) {  // the slice's 256 expanded columns: 4 per id
            const uint32_t base = ids_l1[j] << 2;
            const uint32_t i = j << 2;
            const uint32_t o0 = offsets_l1[i], o1 = offsets_l1[i + 1], o2 = offsets_l1[i + 2], o3 = offsets_l1[i + 3];
            const uint32_t k0 = keep_l1[i], k1 = keep_l1[i + 1], k2 = keep_l1[i + 2], k3 = keep_l1[i + 3];
            const uint32_t f0 = fill_l1[i], f1 = fill_l1[i + 1], f2 = fill_l1[i + 2], f3 = fill_l1[i + 3];
            out_l1[i] = ((base + o0) & k0) | f0;
            out_l1[i + 1] = ((base + o1) & k1) | f1;
            out_l1[i + 2] = ((base + o2) & k2) | f2;
            out_l1[i + 3] = ((base + o3) & k3) | f3;
        }
        if (sentinels) {
            for (uint32_t i = slice_columns; i < columns; ++i) {  // the 32 sentinel columns
                out_l1[i] = (sentinel_l1[i - slice_columns] & keep_l1[i]) | fill_l1[i];
            }
        }
        noc.async_write(out_l1, out, columns * 4, {}, {.page_id = r, .offset_bytes = first_column * 4});
        noc.async_write_barrier();
    }
}
