// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR down, reader: per row tile the devices' statistics.  cb_x is the resident buffer with the slice's residual tiles
// (load_reader.cpp), which the normalized tiles take: compute packs each over the tile it came from.
#include "slices.h"
void kernel_main() {
    const uint32_t stats_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2), branch = get_arg_val<uint32_t>(3);
    constexpr uint32_t slice = get_named_compile_time_arg_val("slice"),
                       devices = get_named_compile_time_arg_val("devices"),
                       ahead = get_named_compile_time_arg_val("ahead");
    constexpr uint32_t cb_x = 0, cb_stats = 1, cb_pick = 4;
    constexpr auto stats_args = TensorAccessorArgs<0>();
    const auto stats = TensorAccessor(stats_args, stats_addr);
    const uint32_t sb = get_tile_size(cb_stats);
    cb_reserve_back(cb_x, count * slice);
    cb_push_back(cb_x, count * slice);
    // ones in column 0 of the rows 8 branch and 8 branch + 4: a matmul with it adds the statistics' columns of the
    // branch's two slices into column 0
    cb_reserve_back(cb_pick, 1);
    auto* pick = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_pick));
    for (uint32_t i = 0; i < 1024; ++i) {
        pick[i] = 0;
    }
    const uint32_t row = branch / 2 * 512 + branch % 2 * 8 * 16;
    pick[row] = pick[row + 4 * 16] = 0x3F80;
    cb_push_back(cb_pick, 1);
    const uint32_t face = branch / 2 * (sb / 4);  // the branch's columns are in the left faces or in the right ones
    for (uint32_t r = 0; r < count; r += ahead) {
        const uint32_t n = count - r < ahead ? count - r : ahead;
        cb_reserve_back(cb_stats, ahead * devices);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t t = first + r + i;
            for (uint32_t d = 0; d < devices; ++d) {
                const uint32_t l1 = get_write_ptr(cb_stats) + (i * devices + d) * sb + face;
                noc_async_read(stats.get_noc_addr(t * devices + d, face), l1, sb / 4);
                noc_async_read(stats.get_noc_addr(t * devices + d, face + sb / 2), l1 + sb / 2, sb / 4);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_stats, n * devices);
    }
    noc_async_read_barrier();
}
