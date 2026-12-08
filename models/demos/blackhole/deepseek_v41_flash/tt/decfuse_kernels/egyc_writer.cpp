// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE=2 with DSV41_EGX_SPREAD=1, gate and output program, writer: egxc_writer.cpp on the core's own
// R row tiles [rt0, rt0 + R) and ND columns. Compact tile (rt, d) rows 4t'..4t'+3 -> rows 0..3 of out tile (t, d).
//
// Compile-time args: 0 T, 1 DPC, 2-6 (unused here), 7 R, 8+ TensorAccessorArgs of out
// Runtime args:      0 out addr, 1 d0, 2 ND, 3 rt0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_OUT = 16;
constexpr uint32_t DT = 160, T4 = 4096;
FORCE_INLINE uint32_t frow(uint32_t r, uint32_t fc) { return (((r >> 4) * 2 + fc) * 256 + (r & 15) * 16) * 4; }
}  // namespace

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t R = get_compile_time_arg_val(7);
    constexpr auto out_args = TensorAccessorArgs<8>();
    const auto oa = TensorAccessor(out_args, get_arg_val<uint32_t>(0), T4);
    const uint32_t d0 = get_arg_val<uint32_t>(1);
    const uint32_t nd = get_arg_val<uint32_t>(2);
    const uint32_t rt0 = get_arg_val<uint32_t>(3);

    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t rt = rt0 + r;
        const uint32_t tv = (T - 8 * rt) < 8 ? (T - 8 * rt) : 8;
        for (uint32_t dd = 0; dd < nd; ++dd) {
            const uint32_t d = d0 + dd;
            cb_wait_front(CB_OUT, 1);
            const uint32_t src = get_read_ptr(CB_OUT);
            for (uint32_t tp = 0; tp < tv; ++tp) {
                const uint64_t dst = oa.get_noc_addr((8 * rt + tp) * DT + d);
                noc_async_write(src + frow(4 * tp, 0), dst, 256);
                noc_async_write(src + frow(4 * tp, 1), dst + 1024, 256);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, 1);
        }
    }
    noc_async_write_barrier();
}
