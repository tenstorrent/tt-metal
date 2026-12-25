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
    constexpr auto out_args = TensorAccessorArgs<7>();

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
}
