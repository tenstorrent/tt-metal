// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// selection_row_spread: the same row as selection_row.cpp
// (sparse[i] = (((ids[i >> 2] << 2) + offsets[r][i]) & keep[i]) | fill[i] for i < 2048, (sentinel[i - 2048] & keep[i])
// | fill[i] after), with the 2080 columns cut into segments of whole 16-column blocks, one segment per data-movement
// RISC (the same source is built for NCRISC with SEL_HALF 0 and for BRISC with SEL_HALF 1; each RISC has its own L1
// scratch). The column loop works on 4 columns per ids word with the loads of one group issued together. Compile-time
// args: TensorAccessorArgs ids, offsets, sentinel, keep, fill, out.  Defines: SEL_HALF, SEL_MAXC (the widest segment in
// columns). Runtime args: 0-5 the addresses, 6 rows, 7 offset rows (1 or >= rows), 8 first column (a multiple of 16), 9
// columns (a multiple of 16).
// PAGED (compile-time define; the unpaged program is unchanged): as in selection_row.cpp each finished value v other
// than 0xFFFFFFFF becomes pt[r][v >> shift] * bs + (v & (bs - 1)) for this segment's columns; every RISC reads page
// table row r into its own L1 buffer after its scratch. Extra compile-time arg: TensorAccessorArgs page table; define
// SEL_PTB (max_blocks); extra runtime args: 10 page table address, 11 shift, 12 bs, 13 max_blocks.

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
    const uint32_t offset_rows = get_arg_val<uint32_t>(7);
    const uint32_t first_column = get_arg_val<uint32_t>(8);
    const uint32_t columns = get_arg_val<uint32_t>(9);
    constexpr uint32_t expanded_columns = 2048, sentinel_columns = 32;
    constexpr uint32_t cb_scratch = 0;
    constexpr uint32_t region =
        (SEL_MAXC * 4 + 64 + 63) & ~63u;  // one buffer: the data, 63 bytes of ids alignment slack
    constexpr uint32_t sentinel_bytes = 192;
#ifdef PAGED
    constexpr uint32_t page_table_region = (SEL_PTB * 4 + 64 + 63) & ~63u;
    constexpr uint32_t stride = 5 * region + sentinel_bytes + page_table_region;
#else
    constexpr uint32_t stride = 5 * region + sentinel_bytes;
#endif
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto offsets_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto sentinel_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto keep_args = TensorAccessorArgs<sentinel_args.next_compile_time_args_offset()>();
    constexpr auto fill_args = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<fill_args.next_compile_time_args_offset()>();
#ifdef PAGED
    constexpr auto page_table_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const uint32_t shift = get_arg_val<uint32_t>(11);
    const uint32_t block_size = get_arg_val<uint32_t>(12);
    const auto page_table = TensorAccessor(page_table_args, get_arg_val<uint32_t>(10));
#endif
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto offsets = TensorAccessor(offsets_args, offsets_addr);
    const auto sentinel = TensorAccessor(sentinel_args, sentinel_addr);
    const auto keep = TensorAccessor(keep_args, keep_addr);
    const auto fill = TensorAccessor(fill_args, fill_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;

    CircularBuffer(cb_scratch).reserve_back(1);
    // cb_scratch is reserved once and never pushed: this RISC's buffers at fixed offsets of its own region
    const uint32_t base = CircularBuffer(cb_scratch).get_write_ptr() + SEL_HALF * stride;
    const uint32_t ids_buf = base, offsets_buf = base + region, keep_buf = base + 2 * region,
                   fill_buf = base + 3 * region, out_buf = base + 4 * region, sentinel_buf = base + 5 * region;
#ifdef PAGED
    const uint32_t page_table_buf = base + 5 * region + sentinel_bytes;
#endif
    const uint32_t main_columns =
        first_column >= expanded_columns
            ? 0
            : (first_column + columns > expanded_columns ? expanded_columns - first_column : columns);
    const uint32_t tail_columns = columns - main_columns;
    // ids bytes start at first_column (4 columns per word): DRAM reads are 64-aligned
    const uint32_t ids_skew = first_column & 63u;
    const CoreLocalMem<uint32_t> ids_dst(ids_buf), offsets_dst(offsets_buf), keep_dst(keep_buf), fill_dst(fill_buf),
        sentinel_dst(sentinel_buf);
    const CoreLocalMem<uint32_t> out_src(out_buf);
#ifdef PAGED
    const CoreLocalMem<uint32_t> page_table_dst(page_table_buf);
#endif

    if (offset_rows == 1 && main_columns) {
        noc.async_read(offsets, offsets_dst, main_columns * 4, {.page_id = 0, .offset_bytes = first_column * 4}, {});
    }
    if (tail_columns) {
        noc.async_read(sentinel, sentinel_dst, sentinel_columns * 4, {.page_id = 0, .offset_bytes = 0}, {});
    }
    for (uint32_t r = 0; r < rows; ++r) {
        if (main_columns) {
            if (offset_rows != 1) {
                noc.async_read(
                    offsets, offsets_dst, main_columns * 4, {.page_id = r, .offset_bytes = first_column * 4}, {});
            }
            noc.async_read(
                ids,
                ids_dst,
                (main_columns >> 2) * 4 + ids_skew,
                {.page_id = r, .offset_bytes = first_column - ids_skew},
                {});
        }
        noc.async_read(keep, keep_dst, columns * 4, {.page_id = r, .offset_bytes = first_column * 4}, {});
        noc.async_read(fill, fill_dst, columns * 4, {.page_id = r, .offset_bytes = first_column * 4}, {});
#ifdef PAGED
        noc.async_read(page_table, page_table_dst, SEL_PTB * 4, {.page_id = r, .offset_bytes = 0}, {});
#endif
        noc.async_read_barrier();
        invalidate_l1_cache();
        const CoreLocalMem<volatile uint32_t> ids_l1(ids_buf + ids_skew);
        const CoreLocalMem<volatile uint32_t> offsets_l1(offsets_buf);
        const CoreLocalMem<volatile uint32_t> keep_l1(keep_buf);
        const CoreLocalMem<volatile uint32_t> fill_l1(fill_buf);
        const CoreLocalMem<volatile uint32_t> out_l1(out_buf);
        const CoreLocalMem<volatile uint32_t> sentinel_l1(sentinel_buf);
        for (uint32_t i = 0; i < main_columns; i += 4) {
            const uint32_t id4 = ids_l1[i >> 2] << 2;
            const uint32_t o0 = offsets_l1[i], o1 = offsets_l1[i + 1], o2 = offsets_l1[i + 2], o3 = offsets_l1[i + 3];
            const uint32_t k0 = keep_l1[i], k1 = keep_l1[i + 1], k2 = keep_l1[i + 2], k3 = keep_l1[i + 3];
            const uint32_t f0 = fill_l1[i], f1 = fill_l1[i + 1], f2 = fill_l1[i + 2], f3 = fill_l1[i + 3];
            out_l1[i] = ((id4 + o0) & k0) | f0;
            out_l1[i + 1] = ((id4 + o1) & k1) | f1;
            out_l1[i + 2] = ((id4 + o2) & k2) | f2;
            out_l1[i + 3] = ((id4 + o3) & k3) | f3;
        }
        for (uint32_t i = main_columns; i < columns; i += 4) {
            const uint32_t s = i + first_column - expanded_columns;
            const uint32_t s0 = sentinel_l1[s], s1 = sentinel_l1[s + 1], s2 = sentinel_l1[s + 2],
                           s3 = sentinel_l1[s + 3];
            const uint32_t k0 = keep_l1[i], k1 = keep_l1[i + 1], k2 = keep_l1[i + 2], k3 = keep_l1[i + 3];
            const uint32_t f0 = fill_l1[i], f1 = fill_l1[i + 1], f2 = fill_l1[i + 2], f3 = fill_l1[i + 3];
            out_l1[i] = (s0 & k0) | f0;
            out_l1[i + 1] = (s1 & k1) | f1;
            out_l1[i + 2] = (s2 & k2) | f2;
            out_l1[i + 3] = (s3 & k3) | f3;
        }
#ifdef PAGED
        const CoreLocalMem<volatile uint32_t> page_table_l1(page_table_buf);
        for (uint32_t i = 0; i < columns; ++i) {
            const uint32_t v = out_l1[i];
            if (v != 0xFFFFFFFFu) {
                out_l1[i] = page_table_l1[v >> shift] * block_size + (v & (block_size - 1));
            }
        }
#endif
        noc.async_write(out_src, out, columns * 4, {}, {.page_id = r, .offset_bytes = first_column * 4});
        noc.async_write_barrier();
    }
}
