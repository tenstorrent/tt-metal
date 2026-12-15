// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Residual Add + RMSNorm Writer + H-Reader (BRISC, NOC1)
// Full-row cb_nx_out (Wt=24 tiles) eliminates all mid-row noc_async_writes_flushed() stalls
// while streaming BLK-tile chunks immediately as TRISC finishes fused Pass 4+5!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t h_addr    = get_arg_val<uint32_t>(0);
    const uint32_t nx_addr   = get_arg_val<uint32_t>(1);
    const uint32_t start_row = get_arg_val<uint32_t>(2);
    const uint32_t num_rows  = get_arg_val<uint32_t>(3);

    constexpr uint32_t Wt            = get_compile_time_arg_val(0); // 24 or 32
    constexpr uint32_t NX_TILE_BYTES = get_compile_time_arg_val(1); // 2048 (BF16) or 1088 (BFP8)
    constexpr uint32_t BLK           = get_compile_time_arg_val(2); // 4
    constexpr auto h_args  = TensorAccessorArgs<3>();
    constexpr auto nx_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_h      = 1;
    constexpr uint32_t cb_nx_out = 16;
    constexpr uint32_t TILE_BYTES = 2048;

    if (num_rows == 0) {
        return;
    }

    const auto h_acc  = TensorAccessor(h_args, h_addr);
    const auto nx_acc = TensorAccessor(nx_args, nx_addr);

    auto read_h_row = [&](uint32_t row) {
        uint32_t base_tid = row * Wt;
        for (uint32_t c = 0; c < Wt; c += BLK) {
            cb_reserve_back(cb_h, BLK);
            uint32_t dst = get_write_ptr(cb_h);
            for (uint32_t i = 0; i < BLK; ++i) {
                noc_async_read_page(base_tid + c + i, h_acc, dst);
                dst += TILE_BYTES;
            }
            noc_async_read_barrier();
            cb_push_back(cb_h, BLK);
        }
    };

    read_h_row(start_row);

    for (uint32_t r = start_row; r < start_row + num_rows; ++r) {
        if (r + 1 < start_row + num_rows) {
            read_h_row(r + 1);
        }

        uint32_t base_tid = r * Wt;
        uint32_t nx_base = get_read_ptr(cb_nx_out);
        for (uint32_t c = 0; c < Wt; c += BLK) {
            cb_wait_front(cb_nx_out, c + BLK);
            uint32_t src = nx_base + c * NX_TILE_BYTES;
            for (uint32_t i = 0; i < BLK; ++i) {
                noc_async_write_page(base_tid + c + i, nx_acc, src);
                src += NX_TILE_BYTES;
            }
        }
        if (r + 1 < start_row + num_rows) {
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_nx_out, Wt);
    }
    noc_async_write_barrier();
}
