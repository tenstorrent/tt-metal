// SPDX-License-Identifier: Apache-2.0
// Prefill round-to-srcB, writer: bf16 tiles [t0, t0 + n) of the output (TILE, interleaved), 2 per pop.
// CT: cb_out, TensorAccessorArgs(out).  RT: out_addr, t0, n.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto oa = TensorAccessorArgs<1>();
    constexpr uint32_t TB = 2048, B = 2;
    const auto out = TensorAccessor(oa, get_arg_val<uint32_t>(0));
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    for (uint32_t t = t0; t < t0 + n; t += B) {
        cb_wait_front(cb_out, B);
        uint32_t s = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < B; ++j, s += TB) {
            noc_async_write(s, out.get_noc_addr(t + j), TB);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, B);
    }
    noc_async_write_barrier();
}
