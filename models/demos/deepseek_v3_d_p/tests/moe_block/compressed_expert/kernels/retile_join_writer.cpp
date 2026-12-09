// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Join: [8, 32] tiles from out_8_cb, one row slice ([8, out_w]) at a time, into the sharded output (32x32 tiles).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "retile_8x32.hpp"

void kernel_main() {
    constexpr uint32_t out_8_cb = get_named_compile_time_arg_val("out_8_cb");
    constexpr uint32_t out_cb = get_named_compile_time_arg_val("out_cb");
    constexpr uint32_t out_w = get_named_compile_time_arg_val("out_w");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    // perf only: skip the copies (the CBs still flow, the data is garbage) to time the compute alone
    constexpr bool no_copies = get_named_compile_time_arg_val("no_copies");
    constexpr bool out_8x32 = get_named_compile_time_arg_val("out_8x32");  // test only: output stays [8, 32]

    const uint32_t base = get_write_ptr(out_cb);
    for (uint32_t rt = 0; rt < row_tiles; ++rt) {
        for (uint32_t s = 0; s < 4; ++s) {
            cb_wait_front(out_8_cb, out_w);
            const uint32_t src = get_read_ptr(out_8_cb);
            for (uint32_t w = 0; w < (no_copies ? 0 : out_w); ++w) {
                for (uint32_t h = 0; h < 2; ++h) {
                    noc_async_write(
                        src + w * retile_8x32::kTile8Bytes + h * retile_8x32::kHalfBytes,
                        get_noc_addr(base + retile_8x32::tensor_offset<out_8x32, out_w>(rt, s, w, h)),
                        retile_8x32::kHalfBytes);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(out_8_cb, out_w);
        }
    }
}
