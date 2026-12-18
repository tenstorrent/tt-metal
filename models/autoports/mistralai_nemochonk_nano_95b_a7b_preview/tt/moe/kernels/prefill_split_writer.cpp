// SPDX-License-Identifier: Apache-2.0
// Prefill gate|down split, writer: per tile row the NG fp32 gate tiles -> logits [T, NG*32] and the NX bf16 x tiles
// -> x [T, NX*32] (both TILE, interleaved). CT: cb_g, cb_x, NG, NX, TensorAccessorArgs(logits, x).
// RT: logits_addr, x_addr, tr0, n_tr.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t NG = get_compile_time_arg_val(2);
    constexpr uint32_t NX = get_compile_time_arg_val(3);
    constexpr auto ga = TensorAccessorArgs<4>();
    constexpr auto xa = TensorAccessorArgs<ga.next_compile_time_args_offset()>();
    const auto lg = TensorAccessor(ga, get_arg_val<uint32_t>(0));
    const auto xo = TensorAccessor(xa, get_arg_val<uint32_t>(1));
    const uint32_t tr0 = get_arg_val<uint32_t>(2);
    const uint32_t n_tr = get_arg_val<uint32_t>(3);
    for (uint32_t tr = tr0; tr < tr0 + n_tr; ++tr) {
        cb_wait_front(cb_g, NG);
        uint32_t s = get_read_ptr(cb_g);
        for (uint32_t j = 0; j < NG; ++j, s += 4096) {
            noc_async_write(s, lg.get_noc_addr(tr * NG + j), 4096);
        }
        cb_wait_front(cb_x, NX);
        s = get_read_ptr(cb_x);
        for (uint32_t j = 0; j < NX; ++j, s += 2048) {
            noc_async_write(s, xo.get_noc_addr(tr * NX + j), 2048);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_g, NG);
        cb_pop_front(cb_x, NX);
    }
    noc_async_write_barrier();
}
