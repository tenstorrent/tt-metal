// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// B2-QSA F-QSA (a), NEW file (selection_row_pipe.cpp stays the default): K-split selection. ONE core per VIRTUAL row v
// = lane * k + s (rows <= 64); the row is 2048/k + 64 columns wide (body_cols + 64): the lane's top-k block ids [s * n,
// (s + 1) * n) (n = 512 / k; the ids tensor is read in place: page = the lane's tile row, byte offset s * n * 4)
// expanded x4, the per-row offsets row, then the 64 tail / sentinel columns (SENT).  Same math as selection_row: out =
// ((ids << 2) + offset) & keep | fill.  The two RISCs (reader / writer kernel, same source, `half` runtime arg) take
// the two column halves of the row.  No cross-core / cross-RISC synchronisation of any kind (data movement only, cb 0
// is reserved once and never pushed, one read barrier, one write barrier). Compile-time args: TensorAccessorArgs ids,
// offsets, keep, fill, out.  Runtime args: 0-4 ids, offsets, keep, fill, out addresses, 5 row (offsets / keep / fill /
// out page), 6 ids page, 7 ids byte offset, 8 n ids, 9 body_cols, 10 width, 11 half, 12 region_bytes (L1 bytes of one
// half: 1024 ids | 4 x width/2 x 4). width / 2 is a multiple of 32 and every column offset is a multiple of 64 B (width
// % 16 == 0 and width / 2 % 16 == 0).
// QSA_PT (P5 fold, D-480; default build unchanged): the ids are LOGICAL blocks of the lane and are mapped to PHYSICAL
// blocks here, through the lane's u32 page table row (tile row `ids_page` of `pt`, `pt_pages` entries, a multiple of
// 16): phys_block = (pt[min(id >> 5, pt_pages - 1)] << 5) | (id & 31); one 64 B read of the table per id of this half
// (every read is 64 B aligned at both ends), a second read barrier, then the same math with phys_block for id.  Extra
// compile-time args: TensorAccessorArgs pt (after out).  Extra runtime args: 13 pt address, 14 pt_pages.  Extra L1
// per half (after `out`): width / 8 slots x 64 B = 8 x width B (the host adds it to region_bytes).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t ids_addr = get_arg_val<uint32_t>(0);
    const uint32_t offsets_addr = get_arg_val<uint32_t>(1);
    const uint32_t keep_addr = get_arg_val<uint32_t>(2);
    const uint32_t fill_addr = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);
    const uint32_t row = get_arg_val<uint32_t>(5);
    const uint32_t ids_page = get_arg_val<uint32_t>(6);
    const uint32_t ids_byte = get_arg_val<uint32_t>(7);
    const uint32_t n_ids = get_arg_val<uint32_t>(8);
    const uint32_t body_cols = get_arg_val<uint32_t>(9);
    const uint32_t width = get_arg_val<uint32_t>(10);
    const uint32_t half = get_arg_val<uint32_t>(11);
    const uint32_t region_bytes = get_arg_val<uint32_t>(12);
    constexpr uint32_t cb_scratch = 0, ids_region = 1024, sentinel = 0xFFFFFFFFu;
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto offsets_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto keep_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto fill_args = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<fill_args.next_compile_time_args_offset()>();
#ifdef QSA_PT
    constexpr auto pt_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const uint32_t pt_addr = get_arg_val<uint32_t>(13);
    const uint32_t pt_pages = get_arg_val<uint32_t>(14);
    const auto pt = TensorAccessor(pt_args, pt_addr);
#endif
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto offsets = TensorAccessor(offsets_args, offsets_addr);
    const auto keep = TensorAccessor(keep_args, keep_addr);
    const auto fill = TensorAccessor(fill_args, fill_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;

    const uint32_t half_cols = width >> 1;
    const uint32_t c0 = half * half_cols, c1 = c0 + half_cols;
    const uint32_t body_end = c1 < body_cols ? c1 : body_cols;
    const uint32_t n_off =
        body_end > c0 ? body_end - c0 : 0;  // body columns of this half (0 for the tail-only half of k = 32)
    CircularBuffer(cb_scratch).reserve_back(1);
    const uint32_t scratch_l1 = CircularBuffer(cb_scratch).get_write_ptr() + half * region_bytes;
    const CoreLocalMem<volatile uint32_t> ids_l1(scratch_l1);
    const CoreLocalMem<volatile uint32_t> offs_l1(scratch_l1 + ids_region);
    const CoreLocalMem<volatile uint32_t> keep_l1(scratch_l1 + ids_region + half_cols * 4);
    const CoreLocalMem<volatile uint32_t> fill_l1(scratch_l1 + ids_region + 2 * half_cols * 4);
    const CoreLocalMem<volatile uint32_t> out_l1(scratch_l1 + ids_region + 3 * half_cols * 4);
#ifdef QSA_PT
    const uint32_t pt_l1 = scratch_l1 + ids_region + 4 * half_cols * 4;  // one 64 B slot per id of this half
    const uint32_t first_id = c0 >> 2;                                   // c0 is a multiple of 32: the half's first id
#endif

    if (n_off != 0) {
        noc.async_read(ids, ids_l1, n_ids * 4, {.page_id = ids_page, .offset_bytes = ids_byte}, {});
        noc.async_read(offsets, offs_l1, n_off * 4, {.page_id = row, .offset_bytes = c0 * 4}, {});
    }
    noc.async_read(keep, keep_l1, half_cols * 4, {.page_id = row, .offset_bytes = c0 * 4}, {});
    noc.async_read(fill, fill_l1, half_cols * 4, {.page_id = row, .offset_bytes = c0 * 4}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
#ifdef QSA_PT
    for (uint32_t j = 0; j < (n_off >> 2); ++j) {  // n_off is a multiple of 32: n_off / 4 ids in this half
        const uint32_t p =
            ids_l1[first_id + j] >> 5;  // an id past the table (a masked / dead pick) reads the last entry
        const uint32_t page = p < pt_pages ? p : pt_pages - 1;
        noc.async_read(
            pt,
            CoreLocalMem<volatile uint32_t>(pt_l1 + j * 64),
            64,
            {.page_id = ids_page, .offset_bytes = (page & ~15u) * 4},
            {});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    const CoreLocalMem<volatile uint32_t> pt_slots(pt_l1);
#endif

    for (uint32_t c = c0; c < c1; ++c) {
        const uint32_t i = c - c0;
#ifdef QSA_PT
        uint32_t token = sentinel;
        if (c < body_cols) {
            const uint32_t id = ids_l1[c >> 2];
            const uint32_t p = id >> 5;
            const uint32_t page = p < pt_pages ? p : pt_pages - 1;
            const uint32_t block = (pt_slots[((c >> 2) - first_id) * 16 + (page & 15)] << 5) | (id & 31);
            token = (block << 2) + offs_l1[i];
        }
#else
        const uint32_t token = c < body_cols ? ((ids_l1[c >> 2] << 2) + offs_l1[i]) : sentinel;
#endif
        out_l1[i] = (token & keep_l1[i]) | fill_l1[i];
    }
    noc.async_write(out_l1, out, half_cols * 4, {}, {.page_id = row, .offset_bytes = c0 * 4});
    noc.async_write_barrier();
}
