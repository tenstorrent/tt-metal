// SPDX-License-Identifier: Apache-2.0
// All-gather probe among the 16 M cores: each core sends `bytes` to its slot on every owner (unicast) or to both M
// columns (multicast), then increments a semaphore on every owner and waits for 16 * rep. Times `reps` rounds.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t a = 0;
    const uint32_t own = get_arg_val<uint32_t>(a++);
    uint32_t xy[16];
    for (uint32_t o = 0; o < 16; ++o) {
        xy[o] = get_arg_val<uint32_t>(a++);
    }
    uint32_t mx[2], mys[2], mye[2], mn[2];
    for (uint32_t c = 0; c < 2; ++c) {
        mx[c] = get_arg_val<uint32_t>(a++);
        mys[c] = get_arg_val<uint32_t>(a++);
        mye[c] = get_arg_val<uint32_t>(a++);
        mn[c] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t own_col = get_arg_val<uint32_t>(a++);
    const uint32_t mode = get_arg_val<uint32_t>(a++);  // 0 unicast, 1 multicast, 2 unicast w/o barrier per dest batch
    const uint32_t bytes = get_arg_val<uint32_t>(a++);
    const uint32_t reps = get_arg_val<uint32_t>(a++);
    const uint32_t src = get_arg_val<uint32_t>(a++);
    const uint32_t dst_base = get_arg_val<uint32_t>(a++);
    const uint32_t out = get_arg_val<uint32_t>(a++);  // L1 address for the result (cycles)
    const uint32_t sem = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    uint64_t t0 = 0;
    for (uint32_t r = 0; r <= reps; ++r) {
        if (r == 1) {
            t0 = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
        const uint32_t dst = dst_base + own * bytes;
        if (mode == 1) {
            for (uint32_t c = 0; c < 2; ++c) {
                const uint64_t mc = get_noc_multicast_addr(mx[c], mys[c], mx[c], mye[c], dst);
                if (c == own_col) {
                    noc_async_write_multicast_loopback_src(src, mc, bytes, mn[c]);
                } else {
                    noc_async_write_multicast(src, mc, bytes, mn[c]);
                }
            }
        } else {
            for (uint32_t o = 0; o < 16; ++o) {
                noc_async_write(src, get_noc_addr(xy[o] >> 16, xy[o] & 0xFFFF, dst), bytes);
            }
        }
        noc_async_write_barrier();
        for (uint32_t o = 0; o < 16; ++o) {
            noc_semaphore_inc(get_noc_addr(xy[o] >> 16, xy[o] & 0xFFFF, sem), 1);
        }
        noc_semaphore_wait_min(sp, 16 * (r + 1));
    }
    const uint32_t t1 = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out) = (t1 - (uint32_t)t0) / (reps ? reps : 1);
}
