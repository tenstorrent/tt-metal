// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: 110-Core Dual-NOC Bank-Staggered Decoder Fused Add + RMSNorm Writer (BRISC, NOC1)
// B is a multiple of the 110 cores (BPC = B / 110 rows per core), with 2-deep CB pipelining!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t h_addr  = get_arg_val<uint32_t>(0);
    const uint32_t nx_addr = get_arg_val<uint32_t>(1);
    const uint32_t base_b  = get_arg_val<uint32_t>(2); // 0..N_CORES-1

    constexpr uint32_t B_DIM   = get_compile_time_arg_val(0); // B
    constexpr uint32_t B_PAD   = get_compile_time_arg_val(1); // B rounded up to a multiple of 32
    constexpr uint32_t BPC     = get_compile_time_arg_val(2); // B / N_CORES
    constexpr uint32_t N_CORES = get_compile_time_arg_val(3); // 110
    constexpr auto h_args  = TensorAccessorArgs<4>();
    constexpr auto nx_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_h    = 1;
    constexpr uint32_t cb_nx   = 17;
    constexpr uint32_t cb_wscr = 18; // 32B zeros

    const auto h_acc  = TensorAccessor(h_args, h_addr);
    const auto nx_acc = TensorAccessor(nx_args, nx_addr);

    uint32_t z_l1 = get_write_ptr(cb_wscr);
    if (B_DIM + base_b < B_PAD) {
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z_l1);
        for (uint32_t i = 0; i < 8; ++i) zp[i] = 0;
    }

    // 1. Read all BPC rows of h[b] on NOC1 (parallel with NCRISC reading x[b] on NOC0!)
    for (uint32_t bi = 0; bi < BPC; ++bi) {
        const uint32_t b = base_b + bi * N_CORES;
        cb_reserve_back(cb_h, 1);
        uint32_t h_l1 = get_write_ptr(cb_h);
        const uint32_t tr = b >> 5;
        const uint32_t ri = b & 31u;
        const uint32_t off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
        const uint32_t row_tile_base = tr * 32u;
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t k = (i + ri) & 31u;
            uint64_t a0 = h_acc.get_noc_addr(row_tile_base + k, off0);
            uint32_t dst = h_l1 + k * 64u;
            noc_async_read(a0, dst, 32u);
            noc_async_read(a0 + 512u, dst + 32u, 32u);
        }
        noc_async_read_barrier();
        cb_push_back(cb_h, 1);
    }

    // 2. Zero padding row while TRISC computes Add + RMSNorm
    if (B_DIM + base_b < B_PAD) {
        uint32_t bp = B_DIM + base_b;
        uint32_t trp = bp >> 5;
        uint32_t rip = bp & 31u;
        uint32_t offp = (rip < 16u) ? (rip * 32u) : (1024u + (rip - 16u) * 32u);
        uint32_t basep = trp * 32u;
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t k = (i + rip) & 31u;
            uint64_t a0 = nx_acc.get_noc_addr(basep + k, offp);
            noc_async_write(z_l1, a0, 32u);
            noc_async_write(z_l1, a0 + 512u, 32u);
        }
    }

    // 3. Bank-staggered scatter of nx[b] into L1 TILE nx_out (zero mid-loop flushed barriers!)
    uint32_t nx_base_l1 = get_read_ptr(cb_nx);
    for (uint32_t bi = 0; bi < BPC; ++bi) {
        const uint32_t b = base_b + bi * N_CORES;
        const uint32_t tr = b >> 5;
        const uint32_t ri = b & 31u;
        const uint32_t off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
        const uint32_t row_tile_base = tr * 32u;
        cb_wait_front(cb_nx, bi + 1u);
        uint32_t nx_l1 = nx_base_l1 + bi * 2048u;
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t k = (i + ri) & 31u;
            uint64_t a0 = nx_acc.get_noc_addr(row_tile_base + k, off0);
            uint32_t src = nx_l1 + k * 64u;
            noc_async_write(src, a0, 32u);
            noc_async_write(src + 32u, a0 + 512u, 32u);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_nx, BPC);
}
