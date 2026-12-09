// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Split: the sharded input (32x32 tiles, [M, K]) into [8, 32] tiles in in_8_cb, one row slice ([8, K]) at a time.
// Also hands the compute the sharded weights (w_cb, w_tiles; 0 tiles: no weights).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "retile_8x32.hpp"

void kernel_main() {
    constexpr uint32_t in_cb = get_named_compile_time_arg_val("in_cb");
    constexpr uint32_t in_8_cb = get_named_compile_time_arg_val("in_8_cb");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    // perf only: skip the copies (the CBs still flow, the data is garbage) to time the compute alone
    constexpr bool no_copies = get_named_compile_time_arg_val("no_copies");
    constexpr bool in_8x32 = get_named_compile_time_arg_val("in_8x32");  // test only: input already [8, 32]
    constexpr uint32_t w_cb = get_named_compile_time_arg_val("w_cb");
    constexpr uint32_t w_tiles = get_named_compile_time_arg_val("w_tiles");

    if constexpr (w_tiles > 0) {
        cb_reserve_back(w_cb, w_tiles);
        cb_push_back(w_cb, w_tiles);
    }

    const uint32_t base = get_read_ptr(in_cb);
    for (uint32_t rt = 0; rt < row_tiles; ++rt) {
        for (uint32_t s = 0; s < 4; ++s) {
            cb_reserve_back(in_8_cb, k_tiles);
            const uint32_t dst = get_write_ptr(in_8_cb);
            for (uint32_t k = 0; k < (no_copies ? 0 : k_tiles); ++k) {
                for (uint32_t h = 0; h < 2; ++h) {
                    noc_async_read(
                        get_noc_addr(base + retile_8x32::tensor_offset<in_8x32, k_tiles>(rt, s, k, h)),
                        dst + k * retile_8x32::kTile8Bytes + h * retile_8x32::kHalfBytes,
                        retile_8x32::kHalfBytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(in_8_cb, k_tiles);
        }
    }
}
