// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE=2 with DSV41_EGX_SPREAD=1, products program, writer: egxa_writer.cpp on the core's own R row
// tiles [rt0, rt0 + R) and ND columns. Kind k of compact tile (rt, d) -> tile (k * NRT + rt, d) of the stacked
// [1, 1, 3 NRT * 32, D] fp32 matmul input.
//
// Compile-time args: 0 T, 1 DPC, 2-6 (unused here), 7 R, 8+ TensorAccessorArgs of p
// Runtime args:      0 p addr, 1 d0, 2 ND, 3 rt0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t R = get_compile_time_arg_val(7);
    constexpr uint32_t NRT = (T + 7) / 8;
    constexpr uint32_t CB_P = 8, DT = 160, T4 = 4096;
    constexpr auto p_args = TensorAccessorArgs<8>();
    const auto pa = TensorAccessor(p_args, get_arg_val<uint32_t>(0), T4);
    const uint32_t d0 = get_arg_val<uint32_t>(1);
    const uint32_t nd = get_arg_val<uint32_t>(2);
    const uint32_t rt0 = get_arg_val<uint32_t>(3);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t dd = 0; dd < nd; ++dd) {
            cb_wait_front(CB_P, 3);
            const uint32_t src = get_read_ptr(CB_P);
            for (uint32_t k = 0; k < 3; ++k) {
                noc_async_write(src + k * T4, pa.get_noc_addr((k * NRT + rt0 + r) * DT + d0 + dd), T4);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_P, 3);
        }
    }
    noc_async_write_barrier();
}
