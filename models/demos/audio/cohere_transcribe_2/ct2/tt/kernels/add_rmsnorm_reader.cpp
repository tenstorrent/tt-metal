// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Residual Add + RMSNorm Reader + X-Writer (NCRISC, NOC0)
// Reads updated s = x + h directly from cb_sum (zero cb_x_out duplicate packing in TRISC!),
// synchronized via tiny 12x32B cb_x_done token CB. Strictly race-free: NCRISC flushes x_out[r-1][c]
// before pushing x[r][c] into cb_x, guaranteeing TRISC never overwrites cb_sum[c] prematurely.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr    = get_arg_val<uint32_t>(0);
    const uint32_t w_addr    = get_arg_val<uint32_t>(1);
    const uint32_t start_row = get_arg_val<uint32_t>(2);
    const uint32_t num_rows  = get_arg_val<uint32_t>(3);

    constexpr uint32_t Wt          = get_compile_time_arg_val(0); // 24
    constexpr uint32_t scaler_pack = get_compile_time_arg_val(1); // packed 2x bf16(1/(Wt*32))
    constexpr uint32_t WRITE_X     = get_compile_time_arg_val(2);
    constexpr uint32_t BLK         = get_compile_time_arg_val(3); // 4
    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_x      = 0;
    constexpr uint32_t cb_w      = 2;
    constexpr uint32_t cb_scaler = 3;
    constexpr uint32_t cb_sum    = 4;
    constexpr uint32_t cb_x_done = 7;
    constexpr uint32_t cb_w_rm   = 8;
    constexpr uint32_t TILE_BYTES = 2048;

    if (num_rows == 0) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, x_addr);
    const auto w_acc = TensorAccessor(w_args, w_addr);
    const uint32_t cb_sum_base = get_read_ptr(cb_sum);

    cb_reserve_back(cb_w_rm, 1);
    const uint32_t w_rm_l1 = get_write_ptr(cb_w_rm);
    noc_async_read_page(0, w_acc, w_rm_l1);

    uint32_t r0_base = start_row * Wt;
    cb_reserve_back(cb_x, BLK);
    {
        uint32_t dst = get_write_ptr(cb_x);
        for (uint32_t i = 0; i < BLK; ++i) {
            noc_async_read_page(r0_base + i, x_acc, dst);
            dst += TILE_BYTES;
        }
    }

    cb_reserve_back(cb_scaler, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) {
            p[i] = scaler_pack;
        }
    }
    cb_push_back(cb_scaler, 1);

    noc_async_read_barrier();
    cb_push_back(cb_x, BLK);

    for (uint32_t c = BLK; c < Wt; c += BLK) {
        cb_reserve_back(cb_x, BLK);
        uint32_t dst = get_write_ptr(cb_x);
        for (uint32_t i = 0; i < BLK; ++i) {
            noc_async_read_page(r0_base + c + i, x_acc, dst);
            dst += TILE_BYTES;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, BLK);
    }

    invalidate_l1_cache();
    cb_reserve_back(cb_w, Wt);
    {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_rm_l1);
        uint32_t w_tile_base = get_write_ptr(cb_w);
        for (uint32_t c = 0; c < Wt; ++c) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_tile_base);
            uint32_t s = c * 16;
            for (uint32_t k = 0; k < 8; ++k) {
                dst[k] = src[s + k];
                dst[128 + k] = src[s + 8 + k];
            }
            w_tile_base += TILE_BYTES;
        }
    }
    cb_push_back(cb_w, Wt);

    for (uint32_t r = start_row + 1; r < start_row + num_rows; ++r) {
        uint32_t prev_base = (r - 1) * Wt;
        uint32_t cur_base  = r * Wt;
        for (uint32_t c = 0; c < Wt; c += BLK) {
            cb_reserve_back(cb_x, BLK);
            uint32_t dst = get_write_ptr(cb_x);
            for (uint32_t i = 0; i < BLK; ++i) {
                noc_async_read_page(cur_base + c + i, x_acc, dst);
                dst += TILE_BYTES;
            }
            if constexpr (WRITE_X != 0) {
                cb_wait_front(cb_x_done, 1);
                uint32_t src = cb_sum_base + c * TILE_BYTES;
                for (uint32_t i = 0; i < BLK; ++i) {
                    noc_async_write_page(prev_base + c + i, x_acc, src);
                    src += TILE_BYTES;
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_x_done, 1);
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, BLK);
        }
    }

    if constexpr (WRITE_X != 0) {
        uint32_t last_base = (start_row + num_rows - 1) * Wt;
        for (uint32_t c = 0; c < Wt; c += BLK) {
            cb_wait_front(cb_x_done, 1);
            uint32_t src = cb_sum_base + c * TILE_BYTES;
            for (uint32_t i = 0; i < BLK; ++i) {
                noc_async_write_page(last_base + c + i, x_acc, src);
                src += TILE_BYTES;
            }
            cb_pop_front(cb_x_done, 1);
        }
        noc_async_write_barrier();
    }
}
