// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// KV broadcaster, NoC side (BRISC, NoC1): every block of CB_KV to the same ring slot of all cores of the grid; the
// 96 attention cores release the ring half by half (two semaphores, by the parity of the half).
#include "dm.hpp"
void kernel_main() {
    if (DBG & (8 | 1024)) return;
    const uint32_t x0 = get_arg_val<uint32_t>(0), y0 = get_arg_val<uint32_t>(1), x1 = get_arg_val<uint32_t>(2), y1 = get_arg_val<uint32_t>(3);
    const uint32_t listb = get_common_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> gl = {.bank_base_address = listb, .page_size = LIST_BYTES};
    const uint32_t tmp = get_write_ptr(CB_IN);
    noc_async_read(gl.get_noc_addr(0), tmp, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t total = 0;
    for (uint32_t l = 0; l < NL; ++l)
        for (uint32_t h = 0; h < NH; ++h) total += rd_word(tmp + 20 * h + 4 * ((L0 + l) % 4 == 3));
    const uint32_t base = get_read_ptr(CB_KV);
    vu32* word = sem_ptr(SEM_KVN);
    const uint64_t fl = get_noc_multicast_addr(x1, y1, x0, y0, get_semaphore(SEM_KVN));
    for (uint32_t b = 0, n; b < total; b += n) {
        const uint32_t half = b / KV_HALF;
        if (b % KV_HALF == 0 && half >= 2) wait_ge(sem_ptr(SEM_KACK0 + (half & 1)), 96 * (half / 2));
        cb_wait_front(CB_KV, 32);
        n = 1;  // one chain for all blocks of this half that are here
        while (n < KV_CHAIN && (b + n) % KV_HALF && b + n < total && cb_pages_available_at_front(CB_KV, 32 * (n + 1))) n++;
        const uint32_t a = base + (b % KV_SLOTS) * 34816;
        noc_async_write_barrier();  // no multicast of ours in flight when a new chain starts (dm.cpp, mcast)
        *word = b + n;
        noc_async_write_multicast(a, get_noc_multicast_addr(x1, y1, x0, y0, a), n * 34816, 109, true);
        noc_semaphore_set_multicast(get_semaphore(SEM_KVN), fl, 109);
        noc_async_writes_flushed();
        cb_pop_front(CB_KV, 32 * n);
    }
    noc_async_full_barrier();
}
