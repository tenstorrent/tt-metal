// SPDX-License-Identifier: Apache-2.0
// Prefill router reader (NCRISC): bias tiles once (16 fp32 32x32 tiles, every row = router_biases), then for each of
// this core's tile rows (32 tokens) the 16 fp32 logit tiles.
// CT: cb_logit, cb_bias, then TensorAccessorArgs(logits), TensorAccessorArgs(bias).
// RT: logits_addr, bias_addr, tr0, n_tr (contiguous tile rows).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_logit = get_compile_time_arg_val(0);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(1);
    constexpr auto la = TensorAccessorArgs<2>();
    constexpr auto ba = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    constexpr uint32_t NT = 16, TB = 4096;
    const auto logits = TensorAccessor(la, get_arg_val<uint32_t>(0));
    const auto bias = TensorAccessor(ba, get_arg_val<uint32_t>(1));
    const uint32_t tr0 = get_arg_val<uint32_t>(2);
    const uint32_t n_tr = get_arg_val<uint32_t>(3);
    if (n_tr == 0) {
        return;
    }
    cb_reserve_back(cb_bias, NT);
    uint32_t d = get_write_ptr(cb_bias);
    for (uint32_t j = 0; j < NT; ++j, d += TB) {
        noc_async_read(bias.get_noc_addr(j), d, TB);
    }
    noc_async_read_barrier();
    cb_push_back(cb_bias, NT);
    for (uint32_t i = 0; i < n_tr; ++i) {
        const uint32_t tr = tr0 + i;
        cb_reserve_back(cb_logit, NT);
        d = get_write_ptr(cb_logit);
        for (uint32_t j = 0; j < NT; ++j, d += TB) {
            noc_async_read(logits.get_noc_addr(tr * NT + j), d, TB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_logit, NT);
    }
}
