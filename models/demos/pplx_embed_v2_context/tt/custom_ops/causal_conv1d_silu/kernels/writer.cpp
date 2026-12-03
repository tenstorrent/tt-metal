// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// causal_conv1d_silu writer (op.py): the St output tiles of unit u (ct = u / B, sequence b = u % B) into
// out [1, B, S, C] TILE (tile (b * St + st) * Ct + ct), BATCH tiles per flush.
// Compile-time: St, Ct, B, BATCH. Runtime: out address, first unit, unit count.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_OUT = 16;
constexpr uint32_t T = 4096;
}  // namespace

void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t B = get_compile_time_arg_val(2);
    constexpr uint32_t BATCH = get_compile_time_arg_val(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    if (n == 0) {
        return;
    }
    const auto og = TensorAccessor(tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(), out_addr, T);
    for (uint32_t u = u0; u < u0 + n; ++u) {
        const uint32_t ct = u / B;
        const uint32_t b = u % B;
        for (uint32_t st0 = 0; st0 < St; st0 += BATCH) {
            cb_wait_front(CB_OUT, BATCH);
            const uint32_t rd = get_read_ptr(CB_OUT);
            for (uint32_t j = 0; j < BATCH; ++j) {
                noc_async_write(rd + j * T, og.get_noc_addr((b * St + st0 + j) * Ct + ct), T);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, BATCH);
        }
    }
    noc_async_write_barrier();
}
