// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// MEM temporal merge: writer. Writes each frame's merged Dt tiles back over its SDPA output (in place).
// Compile-time args: K, H, Rt, Dt, T0, then the TensorAccessor args.
// Runtime args: n_units, per output frame (o_addr, batch index), then per unit (h, r).
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t Rt = get_compile_time_arg_val(2);
    constexpr uint32_t Dt = get_compile_time_arg_val(3);
    constexpr uint32_t T0 = get_compile_time_arg_val(4);
    constexpr auto ta = TensorAccessorArgs<5>();
    constexpr uint32_t cb_out = 16;
    const uint32_t tb = get_tile_size(cb_out);
    const uint32_t n_units = get_arg_val<uint32_t>(0);
    constexpr uint32_t U0 = 1 + 2 * (K - T0);
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t h = get_arg_val<uint32_t>(U0 + 2 * u);
        const uint32_t r = get_arg_val<uint32_t>(U0 + 2 * u + 1);
        for (uint32_t t = T0; t < K; ++t) {
            const auto ao = TensorAccessor(ta, get_arg_val<uint32_t>(1 + 2 * (t - T0)), tb);
            const uint32_t tile0 = ((get_arg_val<uint32_t>(2 + 2 * (t - T0)) * H + h) * Rt + r) * Dt;
            cb_wait_front(cb_out, Dt);
            const uint32_t p = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < Dt; ++i) {
                noc_async_write_page(tile0 + i, ao, p + i * tb);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, Dt);
        }
    }
}
