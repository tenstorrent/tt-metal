// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE=2, products program, writer: the products of compact tile (rt, d), kinds k = 0 (x * x),
// 1 (k * k), 2 ((x * w) * k), go to tile (k * NRT + rt, d) of the stacked [1, 1, 3 NRT * 32, D] fp32 matmul input
// (row block k = the stock chain's k-th matmul input, same rows and columns).
//
// Compile-time args: 0 T, 1 DPC, 2-6 (unused here), 7+ TensorAccessorArgs of p
// Runtime args:      0 p addr, 1 d0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t DPC = get_compile_time_arg_val(1);
    constexpr uint32_t NRT = (T + 7) / 8;
    constexpr uint32_t CB_P = 8, DT = 160, T4 = 4096;
    constexpr auto p_args = TensorAccessorArgs<7>();
    const auto pa = TensorAccessor(p_args, get_arg_val<uint32_t>(0), T4);
    const uint32_t d0 = get_arg_val<uint32_t>(1);
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        for (uint32_t dd = 0; dd < DPC; ++dd) {
            cb_wait_front(CB_P, 3);
            const uint32_t src = get_read_ptr(CB_P);
            for (uint32_t k = 0; k < 3; ++k) {
                noc_async_write(src + k * T4, pa.get_noc_addr((k * NRT + rt) * DT + d0 + dd), T4);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_P, 3);
        }
    }
    noc_async_write_barrier();
}
