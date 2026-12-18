// SPDX-License-Identifier: Apache-2.0
// Hub (BRISC): multicasts the activation [32, Kt tiles] from its L1 into the workers' cb_in0 slot over a
// rectangle that does not contain the hub, signals them, then waits until all workers have gathered their
// output columns into the hub's output buffer.
// Compile-time args: cb_in0, in0_bytes, sem_in0_id, sem_gather_id, num_workers
// Runtime args: x_addr, mx0, my0, mx1, my1, num_dests
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t in0_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t sem_in0_id = get_compile_time_arg_val(2);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(3);
    constexpr uint32_t num_workers = get_compile_time_arg_val(4);
    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t num_dests = get_arg_val<uint32_t>(a++);

    const uint32_t dst_addr = get_write_ptr(cb_in0);
    const uint64_t mc = get_noc_multicast_addr(mx0, my0, mx1, my1, dst_addr);
#ifdef HUB_IN_RECT
    noc_async_write_multicast_loopback_src(x_addr, mc, in0_bytes, num_dests);
#else
    noc_async_write_multicast(x_addr, mc, in0_bytes, num_dests);
#endif
    const uint32_t sem_in0 = get_semaphore(sem_in0_id);
    volatile tt_l1_ptr uint32_t* sem_in0_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_in0);
    *sem_in0_ptr = 1;
#ifdef HUB_IN_RECT
    noc_semaphore_set_multicast_loopback_src(sem_in0, get_noc_multicast_addr(mx0, my0, mx1, my1, sem_in0), num_dests);
#else
    noc_semaphore_set_multicast(sem_in0, get_noc_multicast_addr(mx0, my0, mx1, my1, sem_in0), num_dests);
#endif
    noc_async_write_barrier();
    *sem_in0_ptr = 0;

    volatile tt_l1_ptr uint32_t* sem_g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_gather_id));
    noc_semaphore_wait(sem_g, num_workers);
    noc_semaphore_set(sem_g, 0);
}
