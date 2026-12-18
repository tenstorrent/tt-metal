// SPDX-License-Identifier: Apache-2.0
// Prefill slot sum, writer: fp32 tiles of acc [T, 768] (TILE, interleaved), 2 tiles per group.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto aa = TensorAccessorArgs<1>();
    constexpr uint32_t TB = 4096;
    const auto acc = TensorAccessor(aa, get_arg_val<uint32_t>(0));
    const uint32_t tr0 = get_arg_val<uint32_t>(1);
    const uint32_t n_tr = get_arg_val<uint32_t>(2);
    for (uint32_t tr = tr0; tr < tr0 + n_tr; ++tr) {
        for (uint32_t g = 0; g < 12; ++g) {
            cb_wait_front(cb_out, 2);
            const uint32_t s = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < 2; ++j) {
                noc_async_write(s + j * TB, acc.get_noc_addr(tr * 24 + g * 2 + j), TB);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 2);
        }
    }
    noc_async_write_barrier();
}
