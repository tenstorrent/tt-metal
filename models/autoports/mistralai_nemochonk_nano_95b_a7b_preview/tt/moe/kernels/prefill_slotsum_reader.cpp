// SPDX-License-Identifier: Apache-2.0
// Prefill slot sum, reader: for each token tile row, the 10 slot blocks of ys (row-major bf16 [10T, 768], page = row)
// as row-major 32 x 768 pages into cb_rm. Rows t >= n_valid (bucket padding, never written by the experts) are zeros.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_rm = get_compile_time_arg_val(0);
    constexpr uint32_t NS = get_compile_time_arg_val(1);
    constexpr auto ya = TensorAccessorArgs<2>();
    constexpr uint32_t ROW = 768 * 2;
    const auto ys = TensorAccessor(ya, get_arg_val<uint32_t>(0));
    const uint32_t T = get_arg_val<uint32_t>(1);
    const uint32_t tr0 = get_arg_val<uint32_t>(2);
    const uint32_t n_tr = get_arg_val<uint32_t>(3);
    const uint32_t n_valid = get_arg_val<uint32_t>(4);
    for (uint32_t tr = tr0; tr < tr0 + n_tr; ++tr) {
        for (uint32_t s = 0; s < NS; ++s) {
            cb_reserve_back(cb_rm, 1);
            const uint32_t d = get_write_ptr(cb_rm);
            const uint32_t p0 = s * T + tr * 32;
            for (uint32_t r = 0; r < 32; ++r) {
                if (tr * 32 + r < n_valid) {
                    noc_async_read(ys.get_noc_addr(p0 + r), d + r * ROW, ROW);
                } else {
                    auto* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d + r * ROW);
                    for (uint32_t i = 0; i < ROW / 4; ++i) {
                        z[i] = 0;
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_rm, 1);
        }
    }
}
