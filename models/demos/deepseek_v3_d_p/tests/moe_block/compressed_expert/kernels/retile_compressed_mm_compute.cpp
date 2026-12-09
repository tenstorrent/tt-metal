// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// out[8, N] = x[8, K] @ W[K, N] per row slice, with compressed_custom_mm: [8, 32] activation tiles from in_8_cb, the
// compressed weight shard (per-tile bfp8 / bfp4 / bfp2 / zero, K-major) resident in w_cb, its per-tile format table at
// meta_addr (L1), all of K in one call. retile_custom_mm_compute.cpp with the compressed init and call.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/experimental/compressed_custom_mm.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"

void kernel_main() {
    constexpr uint32_t in_8_cb = get_named_compile_time_arg_val("in_8_cb");
    constexpr uint32_t out_8_cb = get_named_compile_time_arg_val("out_8_cb");
    constexpr uint32_t w_cb = get_named_compile_time_arg_val("w_cb");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t out_w = get_named_compile_time_arg_val("out_w");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t w_tiles = get_named_compile_time_arg_val("w_tiles");
    constexpr uint32_t meta_addr = get_named_compile_time_arg_val("meta_addr");
    constexpr auto layout = ckernel::CustomMmDestLayout::Dense;
    static_assert(k_tiles % 2 == 0 && k_tiles >= 2 && k_tiles <= 254, "compressed_custom_mm: kt_dim even, 2..254");

    ckernel::compressed_custom_mm_block_init<false /*transpose*/, layout>(in_8_cb, w_cb, out_8_cb);
    cb_wait_front(w_cb, w_tiles);
    for (uint32_t slice = 0; slice < row_tiles * 4; ++slice) {
        cb_wait_front(in_8_cb, k_tiles);
        cb_reserve_back(out_8_cb, out_w);
        tile_regs_acquire();
        ckernel::compressed_custom_mm_block<layout>(in_8_cb, w_cb, meta_addr, 0 /*dst_index*/, k_tiles, out_w);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t w = 0; w < out_w; ++w) {
            pack_tile(w, out_8_cb, w);
        }
        tile_regs_release();
        cb_push_back(out_8_cb, out_w);
        cb_pop_front(in_8_cb, k_tiles);
    }
    ckernel::compressed_custom_mm_block_uninit<layout>(out_8_cb);
}
