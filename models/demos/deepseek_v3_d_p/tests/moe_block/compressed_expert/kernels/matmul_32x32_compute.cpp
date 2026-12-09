// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// out[M, N] = x[M, K] @ W[K, N] with the standard matmul (matmul_block_k, as the flat routed expert's gate/up and down
// do): the uncompressed baseline of compressed_mm_32x32_compute.cpp. x, W (one format, e.g. bfp4) and out are sharded
// 32x32 tiles, W resident in w_cb (K-major). Each call takes rt_per_call x tile-rows and all of K; the
// rt_per_call * out_w output tiles fit a 16-bit half-sync DEST (8).
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"

void kernel_main() {
    constexpr uint32_t in_cb = get_named_compile_time_arg_val("in_cb");
    constexpr uint32_t w_cb = get_named_compile_time_arg_val("w_cb");
    constexpr uint32_t out_cb = get_named_compile_time_arg_val("out_cb");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t out_w = get_named_compile_time_arg_val("out_w");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t rt_per_call = get_named_compile_time_arg_val("rt_per_call");
    constexpr uint32_t w_tiles = get_named_compile_time_arg_val("w_tiles");
    static_assert(rt_per_call * out_w <= 8, "rt_per_call * out_w tiles fit a 16-bit half-sync DEST");

    compute_kernel_hw_startup<SrcOrder::Reverse>(in_cb, w_cb, out_cb);
    uint32_t init_rows = rt_per_call;
    matmul_block_init(in_cb, w_cb, 0 /*transpose*/, out_w, init_rows, k_tiles);
    cb_wait_front(w_cb, w_tiles);
    for (uint32_t rt = 0; rt < row_tiles; rt += rt_per_call) {
        const uint32_t rows = row_tiles - rt < rt_per_call ? row_tiles - rt : rt_per_call;
        if (rows != init_rows) {  // (a short last group)
            matmul_block_init(in_cb, w_cb, 0 /*transpose*/, out_w, rows, k_tiles);
            init_rows = rows;
        }
        cb_wait_front(in_cb, rows * k_tiles);
        cb_reserve_back(out_cb, rows * out_w);
        tile_regs_acquire();
        matmul_block_k(in_cb, w_cb, 0, 0, 0 /*idst*/, 0 /*transpose*/, out_w, rows, k_tiles, k_tiles, out_w);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < rows * out_w; ++t) {
            pack_tile(t, out_cb, t);
        }
        tile_regs_release();
        cb_push_back(out_cb, rows * out_w);
        cb_pop_front(in_cb, rows * k_tiles);
    }
}
