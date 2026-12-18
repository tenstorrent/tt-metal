// SPDX-License-Identifier: Apache-2.0
// Attention stage, output core (a free core in an M column): waits until the reducers of its heads wrote their
// output tiles into this core's copy of the M attn buffer (SEM_OUT >= arrivals), multicasts that region down the
// column, then SEM_ATTN += units (its heads) on every other core of the column.
#include "attn_dm.hpp"

using namespace attn;

void kernel_main() {
    const uint32_t attn = get_arg_val<uint32_t>(0);
    const uint32_t bytes = get_arg_val<uint32_t>(1);
    const uint32_t x = get_arg_val<uint32_t>(2);
    const uint32_t y0 = get_arg_val<uint32_t>(3);
    const uint32_t y1 = get_arg_val<uint32_t>(4);
    const uint32_t my_y = get_arg_val<uint32_t>(5);
    const uint32_t units = get_arg_val<uint32_t>(6);
    const uint32_t dbg = get_arg_val<uint32_t>(7);
    const uint32_t arrivals = get_arg_val<uint32_t>(8);
    volatile uint32_t* sem_out = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_OUT));
    noc_semaphore_wait_min(sem_out, arrivals);
    stamp(dbg, 0);
    // sender inside the range: data is not written to self, num_dests excludes self
    noc_async_write_multicast(attn, mc_addr(x, y0, x, y1, attn), bytes, y1 - y0);
    noc_async_write_barrier();
    stamp(dbg, 1);
    const uint32_t sem_attn = get_semaphore(SEM_ATTN);
    if (my_y > y0) {
        const uint32_t n = my_y - y0;
        if (n == 1) {
            noc_semaphore_inc(get_noc_addr(x, y0, sem_attn), units);
        } else {
            noc_semaphore_inc_multicast(mc_addr(x, y0, x, my_y - 1, sem_attn), units, n);
        }
    }
    if (my_y < y1) {
        const uint32_t n = y1 - my_y;
        if (n == 1) {
            noc_semaphore_inc(get_noc_addr(x, y1, sem_attn), units);
        } else {
            noc_semaphore_inc_multicast(mc_addr(x, my_y + 1, x, y1, sem_attn), units, n);
        }
    }
    noc_async_atomic_barrier();
    stamp(dbg, 2);
}
