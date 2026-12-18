// SPDX-License-Identifier: Apache-2.0
// Matmul worker writer (BRISC): waits for the activation multicast (semaphore), exposes it to compute, then
// sends each output tile to the gather core at its column offset and bumps the gather semaphore.
// Compile-time args: cb_in0, cb_out, Kt, out_tile_bytes, sem_in0_id, sem_gather_id
// Runtime args: ncols, hub_noc_x, hub_noc_y, hub_out_addr, col0
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t Kt = get_compile_time_arg_val(2);
    constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t sem_in0_id = get_compile_time_arg_val(4);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(5);

    uint32_t a = 0;
    const uint32_t ncols = get_arg_val<uint32_t>(a++);
    const uint32_t hub_x = get_arg_val<uint32_t>(a++);
    const uint32_t hub_y = get_arg_val<uint32_t>(a++);
    const uint32_t hub_out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);

    volatile tt_l1_ptr uint32_t* sem_in0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_in0_id));
    // the hub multicasts in0 into this core's cb_in0 slot and then sets sem_in0 = 1
    cb_reserve_back(cb_in0, Kt);
    noc_semaphore_wait(sem_in0, 1);
    noc_semaphore_set(sem_in0, 0);
    cb_push_back(cb_in0, Kt);
    if (ncols == 0) {
        return;
    }

    uint64_t dst = get_noc_addr(hub_x, hub_y, hub_out_addr + col0 * out_tile_bytes);
    for (uint32_t n = 0; n < ncols; ++n) {
        cb_wait_front(cb_out, 1);
        noc_async_write(get_read_ptr(cb_out), dst, out_tile_bytes);
        dst += out_tile_bytes;
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
    const uint64_t sem_noc = get_noc_addr(hub_x, hub_y, get_semaphore(sem_gather_id));
    noc_semaphore_inc(sem_noc, 1);
    noc_async_atomic_barrier();
}
