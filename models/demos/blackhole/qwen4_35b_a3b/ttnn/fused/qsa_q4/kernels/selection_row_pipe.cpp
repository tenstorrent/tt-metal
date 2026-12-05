// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PROVENANCE: derived from qsa_q4/kernels/selection_row.cpp (B2-QSA, itself derived from main 4ce3c493b43). Change
// (B2-QSA P2, NEW file; the original stays the default): the core's rows (row_first, row_first + row_step, ... < rows,
// at most 4) are PIPELINED. The original does, per row, read -> barrier -> compute -> write -> barrier (~3-4 us of NoC
// round trips per row, 4 rows per core); here every row's inputs are read into its own scratch slot first (ONE read
// barrier), then each row is computed and its write is issued right away, and ONE write barrier ends the kernel. No
// cross-core / cross-RISC synchronisation of any kind (same data-movement-only kernel, no semaphore, no CB handshake:
// cb_scratch is reserved once and never pushed); the math and the slice / half split are unchanged. L1 layout per half
// (scratch = CB 0 write ptr + half * 16384): sentinel 256 B | shared offsets 512 B | 4 slots of 3072 B =
//   ids 128 | offsets 512 | keep 768 | fill 768 | out 768 (dead rows use out only: their fill row is read straight into
//   out).
// Arguments: identical to selection_row.cpp (runtime args 0-14, compile-time args TensorAccessorArgs ids, offsets,
// sentinel, keep, fill, out).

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
    constexpr uint32_t slice_columns = 128, slice_ids = slice_columns / 4, last_slice = 7;
    constexpr uint32_t cb_scratch = 0, max_rows = 4, slot_bytes = 3072, shared_bytes = 768, half_bytes = 16384;
    constexpr uint32_t ids_off = 0, offs_off = 128, keep_off = 640, fill_off = 1408, out_off = 2176;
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
    const uint32_t scratch_l1 = CircularBuffer(cb_scratch).get_write_ptr() + half * half_bytes;
    const CoreLocalMem<volatile uint32_t> sentinel_l1(scratch_l1);
    const uint32_t shared_offsets_l1 = scratch_l1 + 256;
    const uint32_t slots_l1 = scratch_l1 + shared_bytes;

    if (offset_rows == 1) {
        noc.async_read(
            offsets,
            CoreLocalMem<volatile uint32_t>(shared_offsets_l1),
            slice_columns * 4,
            {.page_id = 0, .offset_bytes = first_column * 4},
            {});
    }
    if (sentinels) {
        noc.async_read(sentinel, sentinel_l1, sentinel_columns * 4, {.page_id = 0, .offset_bytes = 0}, {});
    }
    // phase 1: every row's inputs, no barrier in between
    uint32_t n = 0;
    for (uint32_t r = row_first; r < rows && n < max_rows; r += row_step, ++n) {
        const uint32_t slot = slots_l1 + n * slot_bytes;
        if (r < live_lo || r >= live_hi) {  // dead lane: keep == 0, so the row is fill
            noc.async_read(
                fill,
                CoreLocalMem<volatile uint32_t>(slot + out_off),
                columns * 4,
                {.page_id = r, .offset_bytes = first_column * 4},
                {});
            continue;
        }
        if (offset_rows != 1) {
            noc.async_read(
                offsets,
                CoreLocalMem<volatile uint32_t>(slot + offs_off),
                slice_columns * 4,
                {.page_id = r, .offset_bytes = first_column * 4},
                {});
        }
        noc.async_read(
            ids,
            CoreLocalMem<volatile uint32_t>(slot + ids_off),
            slice_ids * 4,
            {.page_id = r, .offset_bytes = (slice * 2 + half) * slice_ids * 4},
            {});
        noc.async_read(
            keep,
            CoreLocalMem<volatile uint32_t>(slot + keep_off),
            columns * 4,
            {.page_id = r, .offset_bytes = first_column * 4},
            {});
        noc.async_read(
            fill,
            CoreLocalMem<volatile uint32_t>(slot + fill_off),
            columns * 4,
            {.page_id = r, .offset_bytes = first_column * 4},
            {});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    // phase 2: compute each live row and issue its write at once; the slots are disjoint, nothing is reused before the
    // final barrier
    uint32_t k = 0;
    for (uint32_t r = row_first; r < rows && k < n; r += row_step, ++k) {
        const uint32_t slot = slots_l1 + k * slot_bytes;
        const CoreLocalMem<volatile uint32_t> out_l1(slot + out_off);
        if (r >= live_lo && r < live_hi) {
            const CoreLocalMem<volatile uint32_t> ids_l1(slot + ids_off);
            const CoreLocalMem<volatile uint32_t> offsets_l1(offset_rows == 1 ? shared_offsets_l1 : slot + offs_off);
            const CoreLocalMem<volatile uint32_t> keep_l1(slot + keep_off);
            const CoreLocalMem<volatile uint32_t> fill_l1(slot + fill_off);
            for (uint32_t j = 0; j < slice_ids; ++j) {  // the slice's 128 expanded columns: 4 per id
                const uint32_t base = ids_l1[j] << 2;
                const uint32_t i = j << 2;
                const uint32_t o0 = offsets_l1[i], o1 = offsets_l1[i + 1], o2 = offsets_l1[i + 2],
                               o3 = offsets_l1[i + 3];
                const uint32_t k0 = keep_l1[i], k1 = keep_l1[i + 1], k2 = keep_l1[i + 2], k3 = keep_l1[i + 3];
                const uint32_t f0 = fill_l1[i], f1 = fill_l1[i + 1], f2 = fill_l1[i + 2], f3 = fill_l1[i + 3];
                out_l1[i] = ((base + o0) & k0) | f0;
                out_l1[i + 1] = ((base + o1) & k1) | f1;
                out_l1[i + 2] = ((base + o2) & k2) | f2;
                out_l1[i + 3] = ((base + o3) & k3) | f3;
            }
            if (sentinels) {
                for (uint32_t i = slice_columns; i < columns; ++i) {  // the sentinel columns
                    out_l1[i] = (sentinel_l1[i - slice_columns] & keep_l1[i]) | fill_l1[i];
                }
            }
        }
        noc.async_write(out_l1, out, columns * 4, {}, {.page_id = r, .offset_bytes = first_column * 4});
    }
    noc.async_write_barrier();
}
