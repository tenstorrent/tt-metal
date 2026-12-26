// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Gated rows, reader: per unit the devices' statistics tiles and the value tiles; per branch the convolution norm's
// scale; once, the tiles with a one at (j, 0) (a matmul with tile j moves column j to column 0).
#include "ple_common.h"
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(3), end = get_arg_val<uint32_t>(4);
    constexpr auto stats_args = TensorAccessorArgs<0>();
    constexpr auto value_args = TensorAccessorArgs<stats_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    const auto stats = TensorAccessor(stats_args, get_arg_val<uint32_t>(0));
    const auto value = TensorAccessor(value_args, get_arg_val<uint32_t>(1));
    const auto scale = TensorAccessor(scale_args, get_arg_val<uint32_t>(2));
    const Selectors pick(3, 4);
    for (uint32_t j = 0; j < 4; ++j) {
        pick.one(j, j, 0);
    }
    cb_push_back(3, 4);
    for (uint32_t u = first; u < end; ++u) {
        const uint32_t b = u / tile_rows, t = u % tile_rows;
        const bool branch = u == first || t == 0;
        if (branch) {
            fetch(scale, 2, b * hidden, hidden);
        }
        fetch(stats, 0, u * devices, devices);
        fetch(value, 1, t * hidden, hidden);
        noc_async_read_barrier();
        if (branch) {
            cb_push_back(2, hidden);
        }
        cb_push_back(0, devices);
        cb_push_back(1, hidden);
    }
}
