// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Lane sampler fold, writer (BRISC) (lane_fold_reader.cpp): each position's BF16 logits tiles to x16 [R, W] pages
// (rt, ct + k HT) and its maximum to y [R, H] page (rt, ct) (H = HT tiles; y's columns past every fold stay the
// persistent -inf padding).
// runtime args: [p0, p1]; common runtime args: [x16_addr, y_addr]; compile-time args: [cb_x, cb_y, NT, HT, F,
// accessors (x16, y)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p0 = get_arg_val<uint32_t>(0);
    const uint32_t p1 = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_y = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t HT = get_compile_time_arg_val(3);
    constexpr uint32_t F = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile = 2048;
    const auto s_x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), tile);
    const auto s_y = TensorAccessor(y_args, get_common_arg_val<uint32_t>(1), tile);
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t rt = p / HT, ct = p % HT;
#ifndef NOX16
        for (uint32_t k = 0; k < F; ++k) {  // (F tiles per position; a repeated tail tile is not written)
            cb_wait_front(cb_x, 1);
            if (ct + k * HT < NT) {
                noc_async_write(get_read_ptr(cb_x), s_x.get_noc_addr(rt * NT + ct + k * HT), tile);
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_x, 1);
        }
#endif
        cb_wait_front(cb_y, 1);
#ifdef SEG  // (DFLASH_SAMPLE_SEG: y segment-major [SEG R, H / SEG]: tile (rt, ct) -> (s RT + rt, ct % (HT / SEG)))
        constexpr uint32_t HS = HT / SEG;
        noc_async_write(get_read_ptr(cb_y), s_y.get_noc_addr(((ct / HS) * SEG_RT + rt) * HS + ct % HS), tile);
#else
        noc_async_write(get_read_ptr(cb_y), s_y.get_noc_addr(rt * HT + ct), tile);
#endif
        noc_async_writes_flushed();
        cb_pop_front(cb_y, 1);
    }
    noc_async_write_barrier();
}
