// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Dual-NOC reader for ct2_add_rmsnorm:
// - NCRISC reads ONLY cb_x (+ 1D RM gamma cb_w) while BRISC reads cb_res on the opposite NOC!
// - Moves w_acc read AFTER row 0 cb_x so 110-core read of 1-page RM gamma NEVER stalls Step 1!
// - Row 0 uses 4-tile first block for immediate TRISC wakeup, then 8-tile bursts.
// - Rows r >= 1 prefetch all WT tiles in one burst into WT-sized cb_x while TRISC computes row r - 1!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_words_fast(uint32_t addr, uint32_t n_u32, uint32_t val) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

void kernel_main() {
    constexpr uint32_t WT           = get_compile_time_arg_val(0);
    constexpr uint32_t ONE_PAIR     = get_compile_time_arg_val(1);
    constexpr uint32_t W_IS_RM      = get_compile_time_arg_val(2);
    constexpr uint32_t W_PAGE_BYTES = get_compile_time_arg_val(3);

    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t x_addr    = get_arg_val<uint32_t>(0);
    const uint32_t w_addr    = get_arg_val<uint32_t>(1);
    const uint32_t start_row = get_arg_val<uint32_t>(2);
    const uint32_t num_rows  = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_w      = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    constexpr uint32_t cb_w_rm   = tt::CBIndex::c_4;
    constexpr uint32_t tile_bytes = 2048u;

    const auto x_acc = TensorAccessor(x_args, x_addr, tile_bytes);
    const auto w_acc = TensorAccessor(w_args, w_addr, W_PAGE_BYTES);

    bool scaler_pushed = false;
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t base_tile = (start_row + r) * WT;
        if (r == 0u) {
            uint32_t c = 0;
            while (c < WT) {
                const uint32_t step = (c == 0u) ? 4u : 8u;
                const uint32_t blk = (c + step <= WT) ? step : (WT - c);
                cb_reserve_back(cb_x, blk);
                uint32_t xl = get_write_ptr(cb_x);
                for (uint32_t i = 0; i < blk; ++i) {
                    noc_async_read_page(base_tile + c + i, x_acc, xl + i * tile_bytes);
                }
                if (!scaler_pushed) {
                    cb_reserve_back(cb_scaler, 1);
                    fill_words_fast(get_write_ptr(cb_scaler), 512, ONE_PAIR);
                    cb_push_back(cb_scaler, 1);
                    scaler_pushed = true;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, blk);
                c += blk;
            }
            // Load gamma weight AFTER row 0 cb_x finishes (100% hidden behind TRISC Steps 2-4!)
            cb_reserve_back(cb_w, WT);
            uint32_t w_l1 = get_write_ptr(cb_w);
            if constexpr (W_IS_RM != 0u) {
                cb_reserve_back(cb_w_rm, 1);
                uint32_t w_rm_l1 = get_write_ptr(cb_w_rm);
                noc_async_read_page(0, w_acc, w_rm_l1);
                noc_async_read_barrier();
                const uint32_t* src = reinterpret_cast<const uint32_t*>(w_rm_l1);
                for (uint32_t t = 0; t < WT; ++t) {
                    uint32_t* f0 = reinterpret_cast<uint32_t*>(w_l1 + t * tile_bytes);
                    uint32_t* f1 = reinterpret_cast<uint32_t*>(w_l1 + t * tile_bytes + 512u);
                    const uint32_t base = t * 16u;
                    #pragma GCC unroll 8
                    for (uint32_t i = 0; i < 8u; ++i) {
                        f0[i] = src[base + i];
                        f1[i] = src[base + 8u + i];
                    }
                }
                cb_push_back(cb_w, WT);
            } else {
                uint32_t off = start_row % WT;
                for (uint32_t i = 0; i < WT; ++i) {
                    uint32_t col = off + i;
                    if (col >= WT) col -= WT;
                    noc_async_read_page(col, w_acc, w_l1 + col * tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(cb_w, WT);
            }
        } else {
            // Prefetch entire next row in one burst while TRISC finishes row r - 1!
            cb_reserve_back(cb_x, WT);
            uint32_t xl = get_write_ptr(cb_x);
            for (uint32_t i = 0; i < WT; ++i) {
                noc_async_read_page(base_tile + i, x_acc, xl + i * tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, WT);
        }
    }
    if (!scaler_pushed) {
        cb_reserve_back(cb_scaler, 1);
        fill_words_fast(get_write_ptr(cb_scaler), 512, ONE_PAIR);
        cb_push_back(cb_scaler, 1);
    }
}
