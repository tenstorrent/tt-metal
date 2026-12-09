// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// out[M, N] = x[M, K] @ W[K, N] as the flat routed expert blocks it: K in blocks of k_block tiles, one
// compressed_custom_mm call a block, every call accumulating into the same rows * out_w DEST tiles (one
// tile_regs_acquire over all blocks), then one pack.
//
// x (in_cb) is K-block-major: block b is [row_tiles][k_block] tiles, popped after its call. W (w_cb) is the compressed
// shard, row-major [K tiles][out_w], so block b is a contiguous run of variable-size tiles; w_cb has 16-byte pages and
// each call pops its block's bytes, which moves the read pointer (the unpacker's weight base) to the next block. The
// table at meta_addr holds n_blocks words of block sizes (in 16-byte pages), then each block's per-tile format
// metadata, meta_words words a block.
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
    constexpr uint32_t k_block = get_named_compile_time_arg_val("k_block");
    constexpr uint32_t n_blocks = get_named_compile_time_arg_val("n_blocks");
    constexpr uint32_t out_w = get_named_compile_time_arg_val("out_w");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t w_pages = get_named_compile_time_arg_val("w_tiles");
    constexpr uint32_t meta_addr = get_named_compile_time_arg_val("meta_addr");
    constexpr uint32_t meta_words = get_named_compile_time_arg_val("meta_words");
    constexpr auto layout = ckernel::CustomMmDestLayout::Default;  // (the only layout a [32, 32] in0 takes)
    static_assert(k_block % 2 == 0 && k_block >= 2 && k_block <= 254, "full_in0: kt_dim even, 2..254");
    // Default tiles in the DEST sync region: 8 in a 16-bit half-sync DEST, twice that full-sync, half that with fp32
    constexpr uint32_t dest_tiles = (DST_SYNC_MODE == DstSync::SyncFull ? 16 : 8) / (DST_ACCUM_MODE ? 2 : 1);
    static_assert(row_tiles * out_w <= dest_tiles, "row_tiles * out_w Default tiles fit the DEST sync region");

    const volatile uint32_t* block_pages = reinterpret_cast<const volatile uint32_t*>(meta_addr);
    constexpr uint32_t first_meta = meta_addr + n_blocks * sizeof(uint32_t);

    ckernel::compressed_custom_mm_block_init<
        false /*transpose*/,
        layout,
        DST_ACCUM_MODE,
        true /*clear_src*/,
        true /*full_in0*/>(in_cb, w_cb, out_cb);
    cb_wait_front(w_cb, w_pages);
    cb_reserve_back(out_cb, row_tiles * out_w);
    tile_regs_acquire();
    for (uint32_t b = 0; b < n_blocks; ++b) {
        cb_wait_front(in_cb, row_tiles * k_block);
        ckernel::compressed_custom_mm_block<layout, true /*full_in0*/>(
            in_cb, w_cb, first_meta + b * meta_words * sizeof(uint32_t), 0 /*dst_index*/, k_block, out_w, row_tiles);
        cb_pop_front(in_cb, row_tiles * k_block);
        cb_pop_front(w_cb, block_pages[b]);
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
