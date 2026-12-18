// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts v2, writer (BRISC): weighted expert outputs, row-major bf16 pieces of 32 rows x 128 latent
// (one n-block) from cb_yrm, to ys row s*T + t (row-major bf16 [10*T, 768]) at byte offset nb*256.
// CT: cb_list, cb_yrm, MT_MAX, TensorAccessorArgs(ys). RT: ys_addr, T, n_experts.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_list = get_compile_time_arg_val(0);
    constexpr uint32_t cb_yrm = get_compile_time_arg_val(1);
    constexpr uint32_t MT_MAX = get_compile_time_arg_val(2);
    constexpr auto ya = TensorAccessorArgs<3>();
    const auto ys = TensorAccessor(ya, get_arg_val<uint32_t>(0));
    const uint32_t T = get_arg_val<uint32_t>(1);
    const uint32_t ne = get_arg_val<uint32_t>(2);
    for (uint32_t k = 0; k < ne; ++k) {
        cb_wait_front(cb_list, 1);
        auto* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_list));
        const uint32_t n = list[0];
        auto* ent = list + 16;
        for (uint32_t r0 = 0; r0 < n; r0 += MT_MAX * 32) {
            const uint32_t rows = (n - r0) < MT_MAX * 32 ? (n - r0) : MT_MAX * 32;
            const uint32_t mt = (rows + 31) / 32;
            for (uint32_t nb = 0; nb < 6; ++nb) {
                for (uint32_t m = 0; m < mt; ++m) {
                    cb_wait_front(cb_yrm, 1);
                    const uint32_t src = get_read_ptr(cb_yrm);
                    for (uint32_t r = 0; r < 32; ++r) {
                        const uint32_t j = r0 + m * 32 + r;
                        if (j < n) {
                            const uint32_t ts = ent[2 * j];
                            noc_async_write(src + r * 256, ys.get_noc_addr((ts & 15) * T + (ts >> 4), nb * 256), 256);
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_yrm, 1);
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_list, 1);
    }
}
