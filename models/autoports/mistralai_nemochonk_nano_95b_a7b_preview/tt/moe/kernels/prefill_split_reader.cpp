// SPDX-License-Identifier: Apache-2.0
// Prefill gate|down split, reader: per tile row tr of the fused linear's fp32 output [T, (NG + NX) * 32] (TILE,
// interleaved), its NG + NX tiles. CT: cb_in, NG, NX, TensorAccessorArgs(in). RT: in_addr, tr0, n_tr.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t NG = get_compile_time_arg_val(1);
    constexpr uint32_t NX = get_compile_time_arg_val(2);
    constexpr auto ia = TensorAccessorArgs<3>();
    constexpr uint32_t TB = 4096, NT = NG + NX;
    const auto in = TensorAccessor(ia, get_arg_val<uint32_t>(0));
    const uint32_t tr0 = get_arg_val<uint32_t>(1);
    const uint32_t n_tr = get_arg_val<uint32_t>(2);
    for (uint32_t tr = tr0; tr < tr0 + n_tr; ++tr) {
        cb_reserve_back(cb_in, NT);
        uint32_t d = get_write_ptr(cb_in);
        for (uint32_t j = 0; j < NT; ++j, d += TB) {
            noc_async_read(in.get_noc_addr(tr * NT + j), d, TB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, NT);
    }
}
