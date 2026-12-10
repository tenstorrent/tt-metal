// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prefix down matmul split over K (fused_sp_down.py): writer (BRISC, NOC1).
//   1. The group's k range of h ([Mt, kg] of the interleaved [Mt, Kt]) goes to the group's 40 cores in chunks of KX K
//      tiles, k-major in the CB (tile (r, kl) at kl * Mt + r, the same address on every core): the sender (the group's
//      top-left core) reads chunk c, multicasts it to each rectangle and sets the rectangles' semaphore 0 to c + 1;
//      every core pushes chunk c once its semaphore reaches c + 1.
//   2. Per output column c (2i, 2i + 1): groups 1 and 2 send compute's fp32 partial into slot (c * 2 + group - 1) of
//      the group-0 core's partial CB and bump its semaphore 1 + c; the group-0 core hands both partials to compute
//      once they are in, then writes the finished bf16 column into its owner's output shard.
// Compile-time args: Mt, Kt, KX, TensorAccessorArgs(h)
// Runtime args: h_addr, out_addr, k0, chunks, is_final, final noc x, y, partial slot, owner noc x, y (column 2i), owner
// noc x, y (column 2i + 1), is_sender, then on the sender: n_rects, per rect: noc x0, y0, x1, y1, n_cores, has_sender
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KX = get_compile_time_arg_val(2);
    constexpr auto ta_h = TensorAccessorArgs<3>();
    const uint32_t h_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t k0 = get_arg_val<uint32_t>(2);
    const uint32_t nch = get_arg_val<uint32_t>(3);
    const uint32_t is_final = get_arg_val<uint32_t>(4);
    const uint32_t fx = get_arg_val<uint32_t>(5), fy = get_arg_val<uint32_t>(6), pslot = get_arg_val<uint32_t>(7);
    const uint32_t sender = get_arg_val<uint32_t>(12);
    const uint32_t n_rects = sender ? get_arg_val<uint32_t>(13) : 0;
    constexpr uint32_t cb_x = 0, cb_p = 3, cb_part = 4, cb_out = 16;
    const uint32_t tx = get_tile_size(cb_x);
    const uint32_t sem = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);

    cb_reserve_back(cb_x, Mt * KX * nch);
    const uint32_t base = get_write_ptr(cb_x);
    // h pages r * Kt + k (interleaved over the L1 banks): bank and offset per row, stepped incrementally (a divide by
    // the bank count per page was the gather's bottleneck)
    uint32_t bank[Mt], boff[Mt];
    if (sender) {
        for (uint32_t r = 0; r < Mt; ++r) {
            const uint32_t p = r * Kt + k0;
            bank[r] = p % NUM_L1_BANKS;
            boff[r] = h_addr + (p / NUM_L1_BANKS) * tx;
        }
    }
    for (uint32_t c = 0; c < nch; ++c) {
        const uint32_t off = c * KX * Mt * tx, len = KX * Mt * tx;
        if (sender) {
            for (uint32_t kl = c * KX; kl < (c + 1) * KX; ++kl) {
                for (uint32_t r = 0; r < Mt; ++r) {
                    noc_async_read(get_noc_addr_from_bank_id<false>(bank[r], boff[r]), base + (kl * Mt + r) * tx, tx);
                    if (++bank[r] == NUM_L1_BANKS) {
                        bank[r] = 0;
                        boff[r] += tx;
                    }
                }
            }
            noc_async_read_barrier();
            noc_async_writes_flushed();  // the last semaphore multicast has read its source before it changes
            *sem_ptr = c + 1;
            for (uint32_t q = 0; q < n_rects; ++q) {
                const uint32_t x0 = get_arg_val<uint32_t>(14 + 6 * q), y0 = get_arg_val<uint32_t>(15 + 6 * q);
                const uint32_t x1 = get_arg_val<uint32_t>(16 + 6 * q), y1 = get_arg_val<uint32_t>(17 + 6 * q);
                const uint32_t n = get_arg_val<uint32_t>(18 + 6 * q), self = get_arg_val<uint32_t>(19 + 6 * q);
                // NOC1 routes the other way round, so its multicast rectangle runs from the far corner
                const uint64_t md = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, base + off)
                                                   : get_noc_multicast_addr(x1, y1, x0, y0, base + off);
                const uint64_t ms = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, sem)
                                                   : get_noc_multicast_addr(x1, y1, x0, y0, sem);
                if (self) {
                    noc_async_write_multicast_loopback_src(base + off, md, len, n, true);
                    noc_semaphore_set_multicast_loopback_src(sem, ms, n);
                } else {
                    noc_async_write_multicast(base + off, md, len, n, true);
                    noc_semaphore_set_multicast(sem, ms, n);
                }
            }
        } else {
            noc_semaphore_wait_min(sem_ptr, c + 1);
        }
        cb_push_back(cb_x, KX * Mt);
    }

    const uint32_t tp = get_tile_size(cb_p);
    for (uint32_t c = 0; c < 2; ++c) {
        const uint32_t psem = get_semaphore(1 + c);
        if (is_final) {
            cb_reserve_back(cb_p, 2 * Mt);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(psem), 2);
            cb_push_back(cb_p, 2 * Mt);
            cb_wait_front(cb_out, Mt);
            const uint32_t ox = get_arg_val<uint32_t>(8 + 2 * c), oy = get_arg_val<uint32_t>(9 + 2 * c);
            noc_async_write(get_read_ptr(cb_out), get_noc_addr(ox, oy, out_addr), Mt * get_tile_size(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, Mt);
        } else {
            cb_wait_front(cb_part, Mt);
            const uint32_t dst = get_write_ptr(cb_p) + (c * 2 + pslot) * Mt * tp;
            noc_async_write(get_read_ptr(cb_part), get_noc_addr(fx, fy, dst), Mt * tp);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(fx, fy, psem), 1);
            cb_pop_front(cb_part, Mt);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
