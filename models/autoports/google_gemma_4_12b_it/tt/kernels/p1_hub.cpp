// SPDX-License-Identifier: Apache-2.0
// Pre-attention hub (BRISC, outside the worker rectangle): reads x [TH, 120 tiles] (bf16, the previous layer's
// residual copy) into its cb_x and multicasts it to every worker's cb_x (same address), then sets sem_in there.
// Compile-time args: cb_x, KTX, sem_in, TH, then TensorAccessor args of x
// Runtime args: x_addr, mx0, my0, mx1, my1, n_rect
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t KTX = get_compile_time_arg_val(1);
constexpr uint32_t sem_in_id = get_compile_time_arg_val(2);
constexpr uint32_t TH = get_compile_time_arg_val(3);
constexpr uint32_t T16 = TH * 64;

void kernel_main() {
    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t n_rect = get_arg_val<uint32_t>(a++);
    constexpr auto x_args = TensorAccessorArgs<4>();
    const auto xt = TensorAccessor(x_args, x_addr, T16);
    const uint32_t base = get_write_ptr(cb_x);
#ifndef P1_XSKIP  // timing ablation only (DM_ABLATE=xmc): the workers compute on whatever their cb_x holds
    for (uint32_t t = 0; t < KTX; ++t) {
        noc_async_read(xt.get_noc_addr(t), base + t * T16, T16);
    }
    noc_async_read_barrier();
    const uint64_t mc = noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, base)
                                       : get_noc_multicast_addr(mx1, my1, mx0, my0, base);
    noc_async_write_multicast(base, mc, KTX * T16, n_rect);
#endif
    const uint32_t s = get_semaphore(sem_in_id);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s) = 1;
    const uint64_t ms =
        noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, s) : get_noc_multicast_addr(mx1, my1, mx0, my0, s);
    noc_semaphore_set_multicast(s, ms, n_rect);
    noc_async_write_barrier();
}
