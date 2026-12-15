// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Decoder Token Embedding + Layer-0 RMSNorm Writer (BRISC, NOC1)
// B is a multiple of the 110 cores (BPC = B / 110 rows per core).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t hout_addr = get_arg_val<uint32_t>(0);
    const uint32_t base_b    = get_arg_val<uint32_t>(1); // 0..N_CORES-1

    constexpr uint32_t B_DIM   = get_compile_time_arg_val(0); // B
    constexpr uint32_t B_PAD   = get_compile_time_arg_val(1); // B rounded up to a multiple of 32
    constexpr uint32_t BPC     = get_compile_time_arg_val(2); // B / N_CORES
    constexpr uint32_t N_CORES = get_compile_time_arg_val(3); // 110
    constexpr auto hout_args = TensorAccessorArgs<4>();

    constexpr uint32_t cb_h    = 16;
    constexpr uint32_t cb_wscr = 17; // 32B zeros for padding rows

    const auto hout_acc = TensorAccessor(hout_args, hout_addr);

    uint32_t z_l1 = get_write_ptr(cb_wscr);
    if (B_DIM + base_b < B_PAD) {
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z_l1);
        for (uint32_t i = 0; i < 8; ++i) zp[i] = 0;
        uint32_t bp = B_DIM + base_b;
        uint32_t trp = bp >> 5;
        uint32_t rip = bp & 31u;
        uint32_t offp = (rip < 16u) ? (rip * 32u) : (1024u + (rip - 16u) * 32u);
        uint32_t basep = trp * 32u;
        for (uint32_t k = 0; k < 32; ++k) {
            uint64_t a0 = hout_acc.get_noc_addr(basep + k, offp);
            noc_async_write(z_l1, a0, 32u);
            noc_async_write(z_l1, a0 + 512u, 32u);
        }
    }

    for (uint32_t bi = 0; bi < BPC; ++bi) {
        const uint32_t b = base_b + bi * N_CORES;
        cb_wait_front(cb_h, 1);
        uint32_t h_l1 = get_read_ptr(cb_h);

        uint32_t tr = b >> 5;
        uint32_t ri = b & 31u;
        uint32_t off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
        uint32_t row_tile_base = tr * 32u;
        for (uint32_t k = 0; k < 32; ++k) {
            uint64_t a0 = hout_acc.get_noc_addr(row_tile_base + k, off0);
            uint32_t src = h_l1 + k * 64u;
            noc_async_write(src, a0, 32u);
            noc_async_write(src + 32u, a0 + 512u, 32u);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_h, 1);
    }
}
