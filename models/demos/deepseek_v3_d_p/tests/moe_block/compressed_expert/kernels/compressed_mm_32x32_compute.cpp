// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// out[M, N] = x[M, K] @ W[K, N] with compressed_custom_mm on [32, 32] activation tiles (full_in0): no retile. x and
// out are sharded 32x32 tiles; W the compressed weight shard (per-tile bfp8 / bfp4 / bfp2 / zero, K-major) resident in
// w_cb, its per-tile format table at meta_addr. Each call takes rt_per_call x tile-rows (rt_dim): every tile-row is
// one pass over the weight stream, so a weight tile is unpacked once per 32 activation rows. The rt_dim * out_w
// output tiles sit in DEST in the Default layout (64 rows a tile), 8 in a 16-bit half-sync DEST.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/experimental/compressed_custom_mm.h"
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
    constexpr uint32_t meta_addr = get_named_compile_time_arg_val("meta_addr");
    constexpr auto layout = ckernel::CustomMmDestLayout::Default;  // (the only layout a [32, 32] in0 takes)
    static_assert(k_tiles % 2 == 0 && k_tiles >= 2 && k_tiles <= 254, "full_in0: kt_dim even, 2..254");
    static_assert(rt_per_call * out_w <= 8, "rt_per_call * out_w Default tiles fit a 16-bit half-sync DEST");

    ckernel::compressed_custom_mm_block_init<
        false /*transpose*/,
        layout,
        DST_ACCUM_MODE,
        true /*clear_src*/,
        true /*full_in0*/>(in_cb, w_cb, out_cb);
    cb_wait_front(w_cb, w_tiles);
    for (uint32_t rt = 0; rt < row_tiles; rt += rt_per_call) {
        const uint32_t rows = row_tiles - rt < rt_per_call ? row_tiles - rt : rt_per_call;
        cb_wait_front(in_cb, rows * k_tiles);
        cb_reserve_back(out_cb, rows * out_w);
        tile_regs_acquire();
        ckernel::compressed_custom_mm_block<layout, true /*full_in0*/>(
            in_cb, w_cb, meta_addr, 0 /*dst_index*/, k_tiles, out_w, rows);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < rows * out_w; ++t) {
            pack_tile(t, out_cb, t);
        }
        tile_regs_release();
        cb_push_back(out_cb, rows * out_w);
        cb_pop_front(in_cb, rows * k_tiles);
    }
    ckernel::compressed_custom_mm_block_uninit<layout>(out_cb);
}
