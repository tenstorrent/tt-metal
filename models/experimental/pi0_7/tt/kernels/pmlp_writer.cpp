// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prefix gate|up + geglu (fused_pmlp.py): writer (BRISC, NOC1).
//   1. x [Mt, Kt] goes to every core in chunks of KX K tiles, k-major in the CB (tile (r, k) at k * Mt + r, the same
//      address on every core): the sender reads chunk c from interleaved L1, multicasts it to each rectangle and sets
//      the rectangles' semaphore to c + 1; every core pushes chunk c once its semaphore reaches c + 1.
//   2. writes each pair's Mt output tiles (rows 0..Mt-1) to column j of h.
// Compile-time args: Mt, Kt, KX, Np (h width in tiles), TensorAccessorArgs(x), TensorAccessorArgs(h)
// Runtime args: x_addr, h_addr, first pair, n_pairs, is_sender, then on the sender: n_rects, per rect: noc x0, y0, x1,
// y1, n_cores, includes_sender
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KX = get_compile_time_arg_val(2);
    constexpr uint32_t Np = get_compile_time_arg_val(3);
    constexpr auto ta_x = TensorAccessorArgs<4>();
    constexpr auto ta_h = TensorAccessorArgs<ta_x.next_compile_time_args_offset()>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t h_addr = get_arg_val<uint32_t>(1);
    const uint32_t j0 = get_arg_val<uint32_t>(2);
    const uint32_t n_pairs = get_arg_val<uint32_t>(3);
    const uint32_t sender = get_arg_val<uint32_t>(4);
    const uint32_t n_rects = sender ? get_arg_val<uint32_t>(5) : 0;
    constexpr uint32_t cb_x = 0, cb_out = 16;
    const uint32_t tx = get_tile_size(cb_x), to = get_tile_size(cb_out);
    const uint32_t sem = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);

    cb_reserve_back(cb_x, Mt * Kt);
    const uint32_t base = get_write_ptr(cb_x);
    const auto acc_x = TensorAccessor(ta_x, x_addr, tx);
    for (uint32_t c = 0; c < Kt / KX; ++c) {
        const uint32_t off = c * KX * Mt * tx, len = KX * Mt * tx;
        if (sender) {
            for (uint32_t k = c * KX; k < (c + 1) * KX; ++k) {
                for (uint32_t r = 0; r < Mt; ++r) {
                    noc_async_read_page(r * Kt + k, acc_x, base + (k * Mt + r) * tx);
                }
            }
            noc_async_read_barrier();
            noc_async_writes_flushed();  // the last semaphore multicast has read its source before it changes
            *sem_ptr = c + 1;
            for (uint32_t q = 0; q < n_rects; ++q) {
                const uint32_t x0 = get_arg_val<uint32_t>(6 + 6 * q), y0 = get_arg_val<uint32_t>(7 + 6 * q);
                const uint32_t x1 = get_arg_val<uint32_t>(8 + 6 * q), y1 = get_arg_val<uint32_t>(9 + 6 * q);
                const uint32_t n = get_arg_val<uint32_t>(10 + 6 * q), self = get_arg_val<uint32_t>(11 + 6 * q);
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

    const auto acc_h = TensorAccessor(ta_h, h_addr, to);
    for (uint32_t p = 0; p < n_pairs; ++p) {
        for (uint32_t r = 0; r < Mt; ++r) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(r * Np + j0 + p, acc_h, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
