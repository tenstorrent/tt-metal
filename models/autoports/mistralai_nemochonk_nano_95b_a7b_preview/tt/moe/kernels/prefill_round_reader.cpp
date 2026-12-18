// SPDX-License-Identifier: Apache-2.0
// Prefill round-to-srcB, reader: fp32 tiles [t0, t0 + n) of the input (TILE, interleaved), 2 per push.
// CT: cb_in, TensorAccessorArgs(in).  RT: in_addr, t0, n.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr auto ia = TensorAccessorArgs<1>();
    constexpr uint32_t TB = 4096, B = 2;
    const auto in = TensorAccessor(ia, get_arg_val<uint32_t>(0));
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    for (uint32_t t = t0; t < t0 + n; t += B) {
        cb_reserve_back(cb_in, B);
        uint32_t d = get_write_ptr(cb_in);
        for (uint32_t j = 0; j < B; ++j, d += TB) {
            noc_async_read(in.get_noc_addr(t + j), d, TB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, B);
    }
}
