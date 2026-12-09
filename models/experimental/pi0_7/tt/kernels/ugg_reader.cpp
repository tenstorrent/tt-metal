// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused [up | gate] matmul + geglu: reader. h (Mt x Kt tiles, small) goes to every core in K chunks: on the sender core
// the writer kernel reads chunk c into the CB (k-major: tile (r, k) at k * Mt + r, same address on every core) and
// this kernel multicasts it to each rectangle and sets the rectangles' semaphores to c + 1; every core pushes chunk c
// once its semaphore reaches c + 1, so compute starts on the first chunk. No per-block handshakes (the stock 1D
// matmul's in0 multicast is what limits it at 64 rows).
// With PF_H1 > 0, non-sender cores, once h is in, also read the first PF_H1 tiles of their share of the next down
// matmul's weights into CB 7 on this NoC (the writer reads the rest on the other NoC; see ugg_writer.cpp). Compile-time
// args: Mt, Kt, KC (chunk, in K tiles), PF_H1 Runtime args: is_sender, then on senders: n_rects, per rect: noc x0, y0,
// x1, y1, n_cores, includes_sender; on the others (with PF_H1): pf_addr, pf_bank, pf_offset
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KC = get_compile_time_arg_val(2);
    constexpr uint32_t PF_H1 = get_compile_time_arg_val(3);
    const uint32_t sender = get_arg_val<uint32_t>(0);
    const uint32_t n_rects = sender ? get_arg_val<uint32_t>(1) : 0;
    constexpr uint32_t cb_h = 0;
    const uint32_t th = get_tile_size(cb_h);
    const uint32_t sem = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    cb_reserve_back(cb_h, Mt * Kt);
    const uint32_t base = get_write_ptr(cb_h);
    for (uint32_t c = 0; c < Kt / KC; ++c) {
        const uint32_t off = c * KC * Mt * th, len = KC * Mt * th;
        if (sender) {
            noc_semaphore_wait_min(ready, c + 1);  // the writer has read chunk c of h
            noc_async_writes_flushed();            // the last semaphore multicast has read its source before it changes
            *sem_ptr = c + 1;
            for (uint32_t q = 0; q < n_rects; ++q) {
                const uint32_t x0 = get_arg_val<uint32_t>(2 + 6 * q), y0 = get_arg_val<uint32_t>(3 + 6 * q);
                const uint32_t x1 = get_arg_val<uint32_t>(4 + 6 * q), y1 = get_arg_val<uint32_t>(5 + 6 * q);
                const uint32_t n = get_arg_val<uint32_t>(6 + 6 * q), self = get_arg_val<uint32_t>(7 + 6 * q);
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
        cb_push_back(cb_h, KC * Mt);
    }
    if (sender) {
        noc_async_write_barrier();
    }
    if constexpr (PF_H1 > 0) {
        if (!sender) {  // after h: on this NoC the reads would delay the h multicast (ugg 17 -> 27 us)
            noc_async_read(
                get_noc_addr_from_bank_id<true>(
                    get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(1) + get_arg_val<uint32_t>(3)),
                get_write_ptr(7),
                PF_H1 * get_tile_size(7));
            noc_async_read_barrier();
        }
    }
}
