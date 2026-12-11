// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// out[M, N] = x[M, K] @ W[K, N] the way the flat routed expert addresses its operands: nothing is popped, every K
// block is found by tile index. W (w_cb, bfp4-tile pages) holds one compressed K block of k_block x out_w tiles per
// fixed slot of k_block * out_w pages (the weight ring's slots; a block's bytes fill the start of its slot).
//
// x (in_cb) is either
//  * K-block-major (kmajor = 0, gate/up's x blocks): block b is [row_tiles][k_block] tiles from b * row_tiles *
//  k_block,
//  * or k-major (kmajor = 1, down's h): tile (r, k) at k * row_tiles + r, read with in0_k_stride = row_tiles, either
//    all rows in one call (per_row = 0) or one call a row tile (per_row = 1, the down compute's loop).
// The table at meta_addr holds each block's per-tile format metadata, meta_words words a block.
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
    constexpr uint32_t in_tiles = get_named_compile_time_arg_val("in_tiles");
    constexpr uint32_t w_pages = get_named_compile_time_arg_val("w_tiles");
    constexpr uint32_t k_block = get_named_compile_time_arg_val("k_block");
    constexpr uint32_t n_blocks = get_named_compile_time_arg_val("n_blocks");
    constexpr uint32_t out_w = get_named_compile_time_arg_val("out_w");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t meta_addr = get_named_compile_time_arg_val("meta_addr");
    constexpr uint32_t meta_words = get_named_compile_time_arg_val("meta_words");
    constexpr bool kmajor = get_named_compile_time_arg_val("kmajor") != 0;
    constexpr bool per_row = get_named_compile_time_arg_val("per_row") != 0;
    constexpr auto layout = ckernel::CustomMmDestLayout::Default;
    constexpr uint32_t slot_pages = k_block * out_w;
    constexpr uint32_t dest_tiles = (DST_SYNC_MODE == DstSync::SyncFull ? 16 : 8) / (DST_ACCUM_MODE ? 2 : 1);
    static_assert(k_block % 2 == 0 && row_tiles * out_w <= dest_tiles);
    static_assert(!per_row || kmajor);

    ckernel::compressed_custom_mm_block_init<
        false /*transpose*/,
        layout,
        DST_ACCUM_MODE,
        true /*clear_src*/,
        true /*full_in0*/>(in_cb, w_cb, out_cb);
    cb_wait_front(w_cb, w_pages);
    cb_wait_front(in_cb, in_tiles);
    cb_reserve_back(out_cb, row_tiles * out_w);
    tile_regs_acquire();
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint32_t meta = meta_addr + b * meta_words * sizeof(uint32_t);
        if constexpr (!kmajor) {
            ckernel::compressed_custom_mm_block<layout, true /*full_in0*/>(
                in_cb, w_cb, meta, 0, k_block, out_w, row_tiles, b * row_tiles * k_block, b * slot_pages);
        } else if constexpr (!per_row) {
            ckernel::compressed_custom_mm_block<layout, true /*full_in0*/>(
                in_cb, w_cb, meta, 0, k_block, out_w, row_tiles, b * k_block * row_tiles, b * slot_pages, row_tiles);
        } else {
            for (uint32_t r = 0; r < row_tiles; ++r) {
                ckernel::compressed_custom_mm_block<layout, true /*full_in0*/>(
                    in_cb,
                    w_cb,
                    meta,
                    r * out_w,
                    k_block,
                    out_w,
                    1,
                    b * k_block * row_tiles + r,
                    b * slot_pages,
                    row_tiles);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < row_tiles * out_w; ++t) {
        pack_tile(t, out_cb, t);
    }
    tile_regs_release();
    cb_push_back(out_cb, row_tiles * out_w);
    ckernel::compressed_custom_mm_block_uninit<layout>(out_cb);
}
