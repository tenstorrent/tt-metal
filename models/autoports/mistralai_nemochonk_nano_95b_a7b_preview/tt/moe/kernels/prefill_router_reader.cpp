// SPDX-License-Identifier: Apache-2.0
// Prefill router reader (NCRISC): bias tiles once (16 fp32 32x32 tiles, every row = router_biases), then for each of
// this core's tile rows (32 tokens) the 16 fp32 logit tiles.
// CT: cb_logit, cb_bias, TensorAccessorArgs(logits), TensorAccessorArgs(bias), cb_p, cb_key, cb_out, sem_go, sem_done.
// Also takes the second half of each tile row's rows of the range for the top-k (see prefill_router_writer.cpp).
// RT: logits_addr, bias_addr, tr0, n_tr (contiguous tile rows), r0, r1 (tokens of this range).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "prefill_router_rows.hpp"

void kernel_main() {
    constexpr uint32_t cb_logit = get_compile_time_arg_val(0);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(1);
    constexpr auto la = TensorAccessorArgs<2>();
    constexpr auto ba = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    constexpr uint32_t cb_p = get_compile_time_arg_val(ba.next_compile_time_args_offset());
    constexpr uint32_t cb_key = get_compile_time_arg_val(ba.next_compile_time_args_offset() + 1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(ba.next_compile_time_args_offset() + 2);
    constexpr uint32_t sem_go = get_compile_time_arg_val(ba.next_compile_time_args_offset() + 3);
    constexpr uint32_t sem_done = get_compile_time_arg_val(ba.next_compile_time_args_offset() + 4);
    constexpr uint32_t NT = 16, TB = 4096;
    const auto logits = TensorAccessor(la, get_arg_val<uint32_t>(0));
    const auto bias = TensorAccessor(ba, get_arg_val<uint32_t>(1));
    const uint32_t tr0 = get_arg_val<uint32_t>(2);
    const uint32_t n_tr = get_arg_val<uint32_t>(3);
    const uint32_t r0 = get_arg_val<uint32_t>(4);
    const uint32_t r1 = get_arg_val<uint32_t>(5);
    auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go));
    auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done));
    // cb_p / cb_key hold exactly one tile row and cb_out is never pushed: their base addresses are fixed
    const uint32_t* pp = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_p));
    const uint32_t* kk = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_key));
    auto* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_out));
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
        // second half of this tile row's rows, once the writer has p/key (go = i + 1)
        noc_semaphore_wait(go, i + 1);
        asm volatile("" ::: "memory");
        const uint32_t a = r0 > tr * 32 ? r0 - tr * 32 : 0;
        const uint32_t b = r1 < tr * 32 + 32 ? r1 - tr * 32 : 32;
        for (uint32_t r = nemo_moe::pf_row_mid(a, b); r < b; ++r) {
            nemo_moe::pf_row_topk(kk, pp, r, rec + r * 32);
        }
        asm volatile("fence" ::: "memory");
        noc_semaphore_set(done, i + 1);
    }
}
