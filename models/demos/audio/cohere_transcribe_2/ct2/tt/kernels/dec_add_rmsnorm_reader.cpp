// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: 110-Core Dual-NOC Bank-Staggered Decoder Fused Add + RMSNorm Reader (NCRISC, NOC0)
// Reads updated x + h directly from cb_sum (zero cb_xout double-packing!) and caches NOC addresses
// from the read phase to eliminate 160 redundant software modulo-110 divisions on write-back!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t base_b = get_arg_val<uint32_t>(2); // 0..N_CORES-1

    constexpr uint32_t scaler_pack = get_compile_time_arg_val(0); // packed 2x bf16(1/32)
    constexpr uint32_t WRITE_X     = get_compile_time_arg_val(1);
    constexpr uint32_t BPC         = get_compile_time_arg_val(2);
    constexpr uint32_t N_CORES     = get_compile_time_arg_val(3); // 110
    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_x      = 0;
    constexpr uint32_t cb_w      = 2;
    constexpr uint32_t cb_scaler = 3;
    constexpr uint32_t cb_sum    = 4;
    constexpr uint32_t cb_x_done = 16;
    constexpr uint32_t TILE_BYTES = 2048;

    const auto x_acc = TensorAccessor(x_args, x_addr);
    const auto w_acc = TensorAccessor(w_args, w_addr);
    const uint32_t cb_sum_base = get_read_ptr(cb_sum);

    cb_reserve_back(cb_w, 1);
    uint32_t w_l1 = get_write_ptr(cb_w);
    noc_async_read_page(0, w_acc, w_l1);

    cb_reserve_back(cb_scaler, 1);
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) {
            sp[i] = scaler_pack;
        }
    }
    cb_push_back(cb_scaler, 1);

    // Cache NOC addresses during read pass -> zero redundant divisions on write-back!
    uint64_t x_noc[BPC][32];

    for (uint32_t bi = 0; bi < BPC; ++bi) {
        const uint32_t b = base_b + bi * N_CORES;
        cb_reserve_back(cb_x, 1);
        uint32_t x_l1 = get_write_ptr(cb_x);
        const uint32_t tr = b >> 5;
        const uint32_t ri = b & 31u;
        const uint32_t off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
        const uint32_t row_tile_base = tr * 32u;
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t k = (i + ri) & 31u;
            uint64_t a0 = x_acc.get_noc_addr(row_tile_base + k, off0);
            if constexpr (WRITE_X != 0) {
                x_noc[bi][i] = a0;
            }
            uint32_t dst = x_l1 + k * 64u;
            noc_async_read(a0, dst, 32u);
            noc_async_read(a0 + 512u, dst + 32u, 32u);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, 1);
        if (bi == 0u) {
            cb_push_back(cb_w, 1);
        }
    }

    if constexpr (WRITE_X != 0) {
        for (uint32_t bi = 0; bi < BPC; ++bi) {
            const uint32_t b = base_b + bi * N_CORES;
            const uint32_t ri = b & 31u;
            cb_wait_front(cb_x_done, 1);
            uint32_t xout_l1 = cb_sum_base + bi * TILE_BYTES;
            for (uint32_t i = 0; i < 32; ++i) {
                uint32_t k = (i + ri) & 31u;
                uint64_t a0 = x_noc[bi][i];
                uint32_t src = xout_l1 + k * 64u;
                noc_async_write(src, a0, 32u);
                noc_async_write(src + 32u, a0 + 512u, 32u);
            }
            cb_pop_front(cb_x_done, 1);
        }
        noc_async_write_barrier();
    }
}
