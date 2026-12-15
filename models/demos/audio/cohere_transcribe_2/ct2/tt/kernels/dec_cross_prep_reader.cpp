// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Decoder Cross-Q Reshape + RMSNorm -> Sharded L1 Reader
// B is a multiple of the 110 cores (BPC = B / 110 rows per core).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t cq_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr  = get_arg_val<uint32_t>(1);
    const uint32_t base_b  = get_arg_val<uint32_t>(2); // 0..N_CORES-1

    constexpr uint32_t scaler_pack = get_compile_time_arg_val(0); // packed 2x bf16(1/128)
    constexpr uint32_t BPC         = get_compile_time_arg_val(1); // B / N_CORES
    constexpr uint32_t N_CORES     = get_compile_time_arg_val(2); // 110
    constexpr auto cq_args = TensorAccessorArgs<3>();
    constexpr auto w_args  = TensorAccessorArgs<cq_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_x      = 0; // 4*BPC tiles
    constexpr uint32_t cb_w      = 1; // 4 tiles (cqn row-0)
    constexpr uint32_t cb_scaler = 2; // 1 tile (1/128)
    constexpr uint32_t cb_w_rm   = 6; // 1 page (256B compact RM cqn)
    constexpr uint32_t TILE_BYTES = 2048;

    const auto cq_acc = TensorAccessor(cq_args, cq_addr);
    const auto w_acc  = TensorAccessor(w_args, w_addr);

    cb_reserve_back(cb_w_rm, 1);
    uint32_t w_rm_l1 = get_write_ptr(cb_w_rm);
    noc_async_read_page(0, w_acc, w_rm_l1);

    // Fill cb_scaler ONCE
    cb_reserve_back(cb_scaler, 1);
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) {
            sp[i] = scaler_pack;
        }
    }
    cb_push_back(cb_scaler, 1);

    // Double-buffered cb_x (8 tiles = 2 slots): zero padding rows ONLY on bi < 2 (first visit to each slot)!
    for (uint32_t bi = 0; bi < BPC; ++bi) {
        const uint32_t b = base_b + bi * N_CORES;
        cb_reserve_back(cb_x, 4);
        uint32_t x_l1 = get_write_ptr(cb_x);

        uint32_t tr = b >> 5;
        uint32_t ri = b & 31u;
        uint32_t in_off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
        uint32_t row_tile_base = tr * 32u;

        for (uint32_t h = 0; h < 8; ++h) {
            uint32_t dst_off0 = h * 32u;
            uint32_t dst_off1 = 512u + dst_off0;
            uint32_t h_base = row_tile_base + h * 4u;
            for (uint32_t k = 0; k < 4; ++k) {
                uint64_t a0 = cq_acc.get_noc_addr(h_base + k, in_off0);
                uint32_t dst_tile = x_l1 + k * TILE_BYTES;
                noc_async_read(a0, dst_tile + dst_off0, 32u);
                noc_async_read(a0 + 512u, dst_tile + dst_off1, 32u);
            }
        }

        if (bi < 2u) {
            for (uint32_t k = 0; k < 4; ++k) {
                uint32_t* f0_pad = reinterpret_cast<uint32_t*>(x_l1 + k * TILE_BYTES + 256u);
                uint32_t* f1_pad = reinterpret_cast<uint32_t*>(x_l1 + k * TILE_BYTES + 768u);
                uint32_t* f23    = reinterpret_cast<uint32_t*>(x_l1 + k * TILE_BYTES + 1024u);
                for (uint32_t i = 0; i < 64; ++i) { f0_pad[i] = 0; f1_pad[i] = 0; }
                for (uint32_t i = 0; i < 256; ++i) { f23[i] = 0; }
            }
        }

        noc_async_read_barrier();
        cb_push_back(cb_x, 4);

        if (bi == 0u) {
            invalidate_l1_cache();
            cb_reserve_back(cb_w, 4);
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_rm_l1);
            uint32_t w_base = get_write_ptr(cb_w);
            for (uint32_t c = 0; c < 4; ++c) {
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_base);
                uint32_t s = c * 16u;
                for (uint32_t i = 0; i < 8; ++i) {
                    dst[i] = src[s + i];
                    dst[128 + i] = src[s + 8 + i];
                }
                w_base += TILE_BYTES;
            }
            cb_push_back(cb_w, 4);
        }
    }
}
