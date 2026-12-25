// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — worker writer (RISCV_0 / NoC1).
//
//   1. per own row: the partial sum of squares (fp32 tile, column 0) is compacted to 32 contiguous fp32 values in
//      this core's slot of the stats scratch, then written to the same slot on the hub (fp32 on the wire); after the
//      last row: one increment of the hub's partials counter;
//   2. the normalized tiles go to this chip's own slice of the gathered output (page r * G*Wt + p*Wt + c), one barrier
//      per compute block; after the last: one increment of the hub's done counter (the ports may read the slice).
//
// Raw code: the column-0 compaction (32 word copies; no helper moves a tile column to a byte vector).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    constexpr uint32_t cb_partial = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr uint32_t Wt = get_compile_time_arg_val(3);
    constexpr uint32_t compute_block = get_compile_time_arg_val(4);
    constexpr uint32_t sem_local_stats = get_compile_time_arg_val(5);
    constexpr uint32_t sem_done = get_compile_time_arg_val(6);
    constexpr uint32_t retile = get_compile_time_arg_val(7);  // W_local % 32 != 0: gathered tile-aligned, re-tile
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t slice_w = get_compile_time_arg_val(9);  // W_local (logical)
    constexpr uint32_t Wt_out = get_compile_time_arg_val(10);  // tile-cols of the dense output row
    constexpr uint32_t sem_gather_ready = get_compile_time_arg_val(11);
    constexpr uint32_t cb_retile = get_compile_time_arg_val(12);  // 2 scratch tiles: source, output
    constexpr auto out_args = TensorAccessorArgs<13>();  // where the own slice goes (output, or the staging buffer)
    constexpr auto final_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrows = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);
    const uint32_t Mt = get_arg_val<uint32_t>(a++);
    const uint32_t NG = get_arg_val<uint32_t>(a++);
    const uint32_t g = get_arg_val<uint32_t>(a++);  // my column group
    const uint32_t scratch = get_arg_val<uint32_t>(a++);
    const uint32_t hub_x = get_arg_val<uint32_t>(a++);
    const uint32_t hub_y = get_arg_val<uint32_t>(a++);
    const uint32_t final_addr = get_arg_val<uint32_t>(a++);  // dense output (retile only)
    const uint32_t rt_start = get_arg_val<uint32_t>(a++);    // my output tiles (linear over rows x Wt_out)
    const uint32_t rt_count = get_arg_val<uint32_t>(a++);

    // ---- partials -> hub ----
    {
        MaybeDeviceZoneScope("AGR-WR-PARTIAL");
        for (uint32_t t = 0; t < nrows; ++t) {
            cb_wait_front(cb_partial, 1);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_partial));
            const uint32_t slot = scratch + ((p * Mt + row0 + t) * NG + g) * 128;
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
            for (uint32_t r = 0; r < 32; ++r) {
                dst[r] = src[(r < 16) ? (r << 4) : (512 + ((r - 16) << 4))];  // element (r, 0) of faces 0 / 2
            }
            noc_async_write(slot, get_noc_addr(hub_x, hub_y, slot), 128);
            noc_async_write_barrier();  // the slot's bytes left L1 before the CB page is recycled
            cb_pop_front(cb_partial, 1);
        }
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(sem_local_stats)), 1);
    }

    // ---- normalized own slice -> own output ----
    {
        MaybeDeviceZoneScope("AGR-WR-OUT");
        const uint32_t tile_bytes = get_tile_size(cb_out_tiles);
        const auto out = TensorAccessor(out_args, out_addr, tile_bytes);
        constexpr uint32_t GWt = G * Wt;
        for (uint32_t t = 0; t < nrows; ++t) {
            const uint32_t page0 = (row0 + t) * GWt + p * Wt + col0;
            for (uint32_t c = 0; c < ncols; c += compute_block) {
                const uint32_t n = (ncols - c) < compute_block ? (ncols - c) : compute_block;
                cb_wait_front(cb_out_tiles, n);
                uint32_t rptr = get_read_ptr(cb_out_tiles);
                for (uint32_t i = 0; i < n; ++i) {
                    noc_async_write_tile(page0 + c + i, out, rptr);
                    rptr += tile_bytes;
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out_tiles, n);
            }
        }
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(sem_done)), 1);
        noc_async_atomic_barrier();
    }

    // ---- W_local % 32 != 0: every slice is in the staging buffer, tile-aligned per slice; build the dense output ----
    // Output tile (r, j) holds columns [32j, 32j + 32) of the dense row: column gc comes from slice gc / W_local,
    // local column gc % W_local (staging page r*G*Wt + slice*Wt + lc / 32, element column lc % 32). Columns are
    // copied in runs that stay inside one source tile, row by row (both tiles in the 4-face layout).
    if constexpr (retile) {
        {
            MaybeDeviceZoneScope("AGR-WR-GATHER-WAIT");
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_gather_ready)), 1);
        }
        MaybeDeviceZoneScope("AGR-WR-RETILE");
        const uint32_t tile_bytes = get_tile_size(cb_out_tiles);
        const auto staging = TensorAccessor(out_args, out_addr, tile_bytes);
        const auto dense = TensorAccessor(final_args, final_addr, tile_bytes);
        constexpr uint32_t W = G * slice_w;
        constexpr uint32_t GWt = G * Wt;
        const uint32_t src_buf = get_write_ptr(cb_retile);
        const uint32_t dst_buf = src_buf + tile_bytes;
        auto pos = [](uint32_t r, uint32_t c) {
            return (((r >> 4) << 1) + (c >> 4)) * 256 + ((r & 15) << 4) + (c & 15);
        };
        for (uint32_t i = 0; i < rt_count; ++i) {
            const uint32_t t = rt_start + i;
            const uint32_t r = t / Wt_out, j = t % Wt_out;
            uint32_t loaded = 0xFFFFFFFF;
            const uint32_t gc_end = (32 * j + 32) < W ? (32 * j + 32) : W;
            for (uint32_t gc = 32 * j; gc < gc_end;) {
                const uint32_t q = gc / slice_w, lc = gc % slice_w;
                const uint32_t tc = lc >> 5, e = lc & 31;
                uint32_t n = 32 - e;
                if (slice_w - lc < n) {
                    n = slice_w - lc;
                }
                if (gc_end - gc < n) {
                    n = gc_end - gc;
                }
                const uint32_t page = r * GWt + q * Wt + tc;
                if (page != loaded) {
                    noc_async_read_tile(page, staging, src_buf);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    loaded = page;
                }
                const uint32_t oc = gc - 32 * j;
                for (uint32_t row = 0; row < 32; ++row) {
                    for (uint32_t k = 0; k < n; ++k) {
                        if constexpr (elem_bytes == 4) {
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_buf)[pos(row, oc + k)] =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_buf)[pos(row, e + k)];
                        } else {
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst_buf)[pos(row, oc + k)] =
                                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src_buf)[pos(row, e + k)];
                        }
                    }
                }
                gc += n;
            }
            noc_async_write_tile(t, dense, dst_buf);
            noc_async_write_barrier();
        }
    }
}
