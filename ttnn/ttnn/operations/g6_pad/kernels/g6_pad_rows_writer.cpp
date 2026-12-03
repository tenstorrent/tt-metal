// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_pad new_storage_rows writer (RISCV_0 / NOC1), ROW_MAJOR.
//   N1 make_fill_page   -- one slot of c, once per kernel
//   N3 write_fill_units -- units without a source part written from the fill page before the input wait
//   N4 patch_block      -- in each source-bearing slot, c into [0, s_lo - x0) (low padding of the last dim)
//                          and [s_hi - x0, x1 - x0) (high padding): 16 B-aligned runs are local NoC copies from
//                          the same offset of the fill page, sub-16 B fragments RISC stores
//   N5 store_block      -- each source-bearing slot to its output page (+ chunk offset); writes_flushed; pop
//   N6 drain_writes
// Every output byte is written exactly once. The output may be interleaved or sharded (TensorAccessor; a
// width / block / ND-sharded output row is several pages, each unit lies inside one page).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "g6_pad_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_fill = get_compile_time_arg_val(0);
    constexpr uint32_t cb_slots = get_compile_time_arg_val(1);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t block_units = get_compile_time_arg_val(4);
    constexpr uint32_t cpp = get_compile_time_arg_val(5);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t out_row_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t in_row_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t lw = get_compile_time_arg_val(10);
    constexpr uint32_t out_pages_per_row = get_compile_time_arg_val(11);
    constexpr uint32_t dst_page_bytes = get_compile_time_arg_val(12);  // aligned output page (accessor stride)
    constexpr uint32_t fill_seed_bytes = get_compile_time_arg_val(13);
    constexpr bool fill_upfront = get_compile_time_arg_val(14) != 0;
    constexpr bool two_segments = get_compile_time_arg_val(15) != 0;
    constexpr uint32_t geom = 16;
    constexpr auto dst_args = TensorAccessorArgs<geom + g6_pad::G6_GEOM_ARGS>();
    constexpr uint32_t NOC_ALIGN = 16;  // sub-16 B fragments are RISC stores

    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t num_a = get_arg_val<uint32_t>(2);
    const uint32_t fill_bits = get_arg_val<uint32_t>(3);
    const uint32_t rot = get_arg_val<uint32_t>(4);
    const uint32_t start_b = two_segments ? get_arg_val<uint32_t>(5) : 0;
    const uint32_t num_b = two_segments ? get_arg_val<uint32_t>(6) : 0;
    const uint32_t rot_b = two_segments ? get_arg_val<uint32_t>(7) : 0;

    const uint32_t num_units = num_a + num_b;
    if (num_units == 0) {
        return;
    }

    const auto dst = TensorAccessor(dst_args, dst_addr, dst_page_bytes);
    using Walker = g6_pad::NdWalker<geom>;
    using Unit = g6_pad::RowUnit<cpp, chunk_bytes, out_page_bytes, out_row_bytes, in_row_bytes, lw>;

    const uint32_t fill_base = get_write_ptr(cb_fill);
    {
        DeviceZoneScopedN("make_fill_page");
        g6_pad::make_fill_page<elem_bytes, false, slot_bytes, fill_seed_bytes>(fill_base, fill_bits);
    }

    auto dst_noc = [&](const Walker& w, const Unit& u) -> uint64_t {
        return dst.get_noc_addr(w.outer * out_pages_per_row + u.p, u.c * chunk_bytes);
    };

    using Cursor = g6_pad::SegmentCursor<Walker, two_segments>;
    Cursor cur(start, num_a, rot, start_b, num_b, rot_b);
    auto write_fill_units = [&](const Cursor& from, uint32_t count) {
        DeviceZoneScopedN("write_fill_units");
        Cursor c = from;
        for (uint32_t k = 0; k < count; ++k) {
            const Unit u(c.w.inner(), c.w.source_bearing());
            if (!u.empty() && !u.has_source()) {
                noc_async_write(fill_base, dst_noc(c.w, u), u.x1 - u.x0);
            }
            c.advance();
        }
    };
    if constexpr (fill_upfront) {
        write_fill_units(cur, num_units);
    }

    const uint32_t num_blocks = (num_units + block_units - 1) / block_units;
    uint32_t remaining = num_units;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t extent = remaining < block_units ? remaining : block_units;
        if constexpr (!fill_upfront) {
            write_fill_units(cur, extent);
        }
        {
            DeviceZoneScopedN("patch_block");
            cb_wait_front(cb_slots, block_units);
            if constexpr (lw != 0 || in_row_bytes + lw < out_row_bytes) {
                const uint32_t slot_base = get_read_ptr(cb_slots);
                bool noc_patched = false;
                Cursor c = cur;
                for (uint32_t k = 0; k < extent; ++k) {
                    const Unit u(c.w.inner(), c.w.source_bearing());
                    if (u.has_source()) {
                        const uint32_t base = slot_base + k * slot_bytes;
                        const uint32_t head = u.s_lo - u.x0;
                        const uint32_t tail = u.s_hi - u.x0;
                        const uint32_t len = u.x1 - u.x0;
                        if (head != 0) {  // [0, head): NoC for the 16 B-aligned prefix, RISC for the rest
                            const uint32_t h16 = head & ~(NOC_ALIGN - 1);
                            if (h16 != 0) {
                                noc_async_write(fill_base, get_noc_addr(base), h16);
                                noc_patched = true;
                            }
                            if (head > h16) {
                                dataflow_kernel_lib::fill_l1_range<elem_bytes>(base + h16, head - h16, fill_bits);
                            }
                        }
                        if (tail < len) {  // [tail, len): RISC up to the next 16 B boundary, then NoC
                            uint32_t t16 = (tail + NOC_ALIGN - 1) & ~(NOC_ALIGN - 1);
                            t16 = t16 < len ? t16 : len;
                            if (t16 > tail) {
                                dataflow_kernel_lib::fill_l1_range<elem_bytes>(base + tail, t16 - tail, fill_bits);
                            }
                            if (len > t16) {
                                noc_async_write(fill_base + t16, get_noc_addr(base + t16), len - t16);
                                noc_patched = true;
                            }
                        }
                    }
                    c.advance();
                }
                if (noc_patched) {
                    noc_async_write_barrier();
                }
            }
        }
        {
            DeviceZoneScopedN("store_block");
            const uint32_t slot_base = get_read_ptr(cb_slots);
            for (uint32_t k = 0; k < extent; ++k) {
                const Unit u(cur.w.inner(), cur.w.source_bearing());
                if (u.has_source()) {
                    noc_async_write(slot_base + k * slot_bytes, dst_noc(cur.w, u), u.x1 - u.x0);
                }
                cur.advance();
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_slots, block_units);
        }
        remaining -= extent;
    }

    {
        DeviceZoneScopedN("drain_writes");
        noc_async_write_barrier();
    }
}
