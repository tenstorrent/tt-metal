// SPDX-License-Identifier: Apache-2.0
// Pre-attention head-norm reducer, data movement (BRISC). Workers write their per-head partial sums of squares
// (fp32 [TH, 32] tiles) into this core's cb_slot and bump sem_rp; when all NSLOT have arrived, compute turns them
// into one rinv tile per head, which this kernel multicasts into every worker's cb_rinv (same address).
// Compile-time args: cb_slot, cb_rinv, sem_rp, sem_rinv, NSLOT, NH, TH
// Runtime args: mx0, my0, mx1, my1, n_rect
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_slot = get_compile_time_arg_val(0);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(1);
constexpr uint32_t sem_rp_id = get_compile_time_arg_val(2);
constexpr uint32_t sem_rinv_id = get_compile_time_arg_val(3);
constexpr uint32_t NSLOT = get_compile_time_arg_val(4);
constexpr uint32_t NH = get_compile_time_arg_val(5);
constexpr uint32_t TH = get_compile_time_arg_val(6);
constexpr uint32_t T32 = TH * 128;

void kernel_main() {
    uint32_t a = 0;
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t n_rect = get_arg_val<uint32_t>(a++);
    cb_reserve_back(cb_slot, NSLOT);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rp_id)), NSLOT);
    cb_push_back(cb_slot, NSLOT);
    cb_wait_front(cb_rinv, NH);
    const uint32_t src = get_read_ptr(cb_rinv);
    const uint64_t mc = noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, src)
                                       : get_noc_multicast_addr(mx1, my1, mx0, my0, src);
    noc_async_write_multicast(src, mc, NH * T32, n_rect);
    const uint32_t s = get_semaphore(sem_rinv_id);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s) = 1;
    const uint64_t ms =
        noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, s) : get_noc_multicast_addr(mx1, my1, mx0, my0, s);
    noc_semaphore_set_multicast(s, ms, n_rect);
    noc_async_write_barrier();
    cb_pop_front(cb_rinv, NH);
}
