// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Statistics, reader: per unit the key, query and value tiles; per branch the dot product's scale; once, the tiles
// whose column j is all ones (a matmul with tile j puts a tile's row sums in column j).
#include "ple_common.h"
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(4), end = get_arg_val<uint32_t>(5);
    constexpr auto key_args = TensorAccessorArgs<0>();
    constexpr auto query_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto value_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    const auto key = TensorAccessor(key_args, get_arg_val<uint32_t>(0));
    const auto query = TensorAccessor(query_args, get_arg_val<uint32_t>(1));
    const auto value = TensorAccessor(value_args, get_arg_val<uint32_t>(2));
    const auto scale = TensorAccessor(scale_args, get_arg_val<uint32_t>(3));
    const Selectors ones(4, 4);
    for (uint32_t j = 0; j < 4; ++j) {
        for (uint32_t r = 0; r < 32; ++r) {
            ones.one(j, r, j);
        }
    }
    cb_push_back(4, 4);
    for (uint32_t u = first; u < end; ++u) {
        const uint32_t b = u / tile_rows, t = u % tile_rows;
        const bool branch = u == first || t == 0;
        if (branch) {
            fetch(scale, 3, b * hidden, hidden);
        }
        fetch(key, 0, (t * branches + b) * hidden, hidden);
        fetch(query, 1, u * hidden, hidden);
        fetch(value, 2, t * hidden, hidden);
        noc_async_read_barrier();
        if (branch) {
            cb_push_back(3, hidden);
        }
        cb_push_back(0, hidden);
        cb_push_back(1, hidden);
        cb_push_back(2, hidden);
    }
}
