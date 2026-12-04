// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_pad new_storage_rows reader (RISCV_1 / NOC0), ROW_MAJOR.
// unit = (output row, u): bytes [x0, x1) of one output page (g6_pad_common.hpp RowUnit). For a source-bearing
// unit the source bytes are read into the slot at offset s_lo - x0, split at input page boundaries (a width /
// block / ND-sharded input row spans several pages). A read whose source and slot offsets differ modulo the
// NoC alignment (low padding of the last dim, odd shard widths) lands in a staging buffer at the source's own
// offset and is moved into place by RISC (copy_l1). Fill-only units are never read.
// N2 load_block: reserve block_units slots, issue the reads, ONE barrier, push block_units (nominal).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "g6_pad_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_slots = get_compile_time_arg_val(0);
    constexpr uint32_t cb_staging = get_compile_time_arg_val(1);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t block_units = get_compile_time_arg_val(3);
    constexpr uint32_t cpp = get_compile_time_arg_val(4);  // chunks per output page
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(6);  // logical output page (row or shard row)
    constexpr uint32_t out_row_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t in_row_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t lw = get_compile_time_arg_val(9);              // low padding of the last dim, bytes
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(10);  // logical input page
    constexpr uint32_t in_pages_per_row = get_compile_time_arg_val(11);
    constexpr uint32_t src_page_bytes = get_compile_time_arg_val(12);  // aligned input page (accessor stride)
    constexpr uint32_t src_align = get_compile_time_arg_val(13);       // NoC read alignment of the source
    constexpr bool two_segments = get_compile_time_arg_val(14) != 0;
    constexpr uint32_t geom = 15;
    constexpr auto src_args = TensorAccessorArgs<geom + g6_pad::G6_GEOM_ARGS>();

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t num_a = get_arg_val<uint32_t>(2);
    const uint32_t rot = get_arg_val<uint32_t>(3);
    const uint32_t start_b = two_segments ? get_arg_val<uint32_t>(4) : 0;
    const uint32_t num_b = two_segments ? get_arg_val<uint32_t>(5) : 0;
    const uint32_t rot_b = two_segments ? get_arg_val<uint32_t>(6) : 0;

    const uint32_t num_units = num_a + num_b;
    if (num_units == 0) {
        return;
    }

    const auto src = TensorAccessor(src_args, src_addr, src_page_bytes);
    using Walker = g6_pad::NdWalker<geom>;
    using Unit = g6_pad::RowUnit<cpp, chunk_bytes, out_page_bytes, out_row_bytes, in_row_bytes, lw>;
    g6_pad::SegmentCursor<Walker, two_segments> cur(start, num_a, rot, start_b, num_b, rot_b);
    const uint32_t staging_base = get_write_ptr(cb_staging);  // reader-owned scratch, never pushed

    const uint32_t num_blocks = (num_units + block_units - 1) / block_units;
    uint32_t remaining = num_units;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        DeviceZoneScopedN("load_block");
        const uint32_t extent = remaining < block_units ? remaining : block_units;
        cb_reserve_back(cb_slots, block_units);
        const uint32_t slot_base = get_write_ptr(cb_slots);
        for (uint32_t k = 0; k < extent; ++k) {
            const Walker& w = cur.w;
            const Unit unit(w.inner(), w.source_bearing());
            if (unit.has_source()) {
                uint32_t a = unit.s_lo - lw;  // byte offset in the source row
                uint32_t n = unit.s_hi - unit.s_lo;
                uint32_t dst = slot_base + k * slot_bytes + (unit.s_lo - unit.x0);
                const uint32_t page0 = w.source_page() * in_pages_per_row;
                while (n != 0) {
                    const uint32_t q = a / in_page_bytes;
                    const uint32_t off = a - q * in_page_bytes;
                    const uint32_t room = in_page_bytes - off;
                    const uint32_t m = n < room ? n : room;
                    const uint64_t na = src.get_noc_addr(page0 + q, off);
                    const uint32_t na_lo = static_cast<uint32_t>(na) & (src_align - 1);
                    if (na_lo == (dst & (src_align - 1))) {
                        noc_async_read(na, dst, m);
                    } else {
                        const uint32_t stage = staging_base + na_lo;
                        noc_async_read(na, stage, m);
                        noc_async_read_barrier();
                        g6_pad::copy_l1(dst, stage, m);
                    }
                    a += m;
                    dst += m;
                    n -= m;
                }
            }
            cur.advance();
        }
        noc_async_read_barrier();
        cb_push_back(cb_slots, block_units);
        remaining -= extent;
    }
}
