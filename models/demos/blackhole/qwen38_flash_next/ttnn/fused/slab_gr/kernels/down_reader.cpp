// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR down, reader: per row tile the devices' statistics and the slice's
// residual tiles.  cb_x is the resident buffer the normalized tiles take: compute packs each over the tile it came
// from.
#include "slices.h"
void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0), stats_addr = get_arg_val<uint32_t>(1),
                   first = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3),
                   branch = get_arg_val<uint32_t>(4), offset = get_arg_val<uint32_t>(5);
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                       slice = get_named_compile_time_arg_val("slice"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows"),
                       devices = get_named_compile_time_arg_val("devices"),
                       ahead = get_named_compile_time_arg_val("ahead");
    constexpr uint32_t cb_x = 0, cb_stats = 1, cb_pick = 4;
    constexpr auto residual_args = TensorAccessorArgs<0>();
    constexpr auto stats_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto stats = TensorAccessor(stats_args, stats_addr);
    const uint32_t xb = get_tile_size(cb_x), sb = get_tile_size(cb_stats);
    // a one at (4 branch, 0): a matmul with it moves the statistics' column 4 branch to column 0
    cb_reserve_back(cb_pick, 1);
    auto* pick = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_pick));
    for (uint32_t i = 0; i < 1024; ++i) {
        pick[i] = 0;
    }
    pick[4 * branch * 16] = 0x3F80;
    cb_push_back(cb_pick, 1);
    // the statistics' buffer holds `ahead` row tiles, cb_x all of them
    for (uint32_t r = 0; r < count; r += ahead) {
        const uint32_t n = count - r < ahead ? count - r : ahead;
        cb_reserve_back(cb_stats, ahead * devices);
        cb_reserve_back(cb_x, n * slice);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t t = first + r + i;
            for (uint32_t d = 0; d < devices; ++d) {  // the branches' columns are in the left faces
                const uint32_t l1 = get_write_ptr(cb_stats) + (i * devices + d) * sb;
                noc_async_read(stats.get_noc_addr(t * devices + d), l1, sb / 4);
                noc_async_read(stats.get_noc_addr(t * devices + d, sb / 2), l1 + sb / 2, sb / 4);
            }
            read_pages(
                residual, (branch * tile_rows + t) * hidden + offset, slice, get_write_ptr(cb_x) + i * slice * xb, xb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_stats, n * devices);
        cb_push_back(cb_x, n * slice);
    }
    noc_async_read_barrier();
}
