// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Microbenchmark of the flat routed expert's matmul calls, plain (bfp4 weights, matmul_block_k / matmul_block as
// production) or compressed (compressed_custom_mm_block), weights resident in L1 in ring-slot layout (block b at
// tile b * k_block * out_w, [k][c] inside), repeated `reps` times.
//  mode 0 (gate/up): x K-block-major [b][r][k]; one call per K block over all row_tiles rows; plain: matmul_block_k.
//  mode 1 (down): h k-major [k][r]; per row tile, one call per K block (compressed) or one matmul_block per K tile
//  (plain, as down_compute.cpp).
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/compressed_custom_mm.h"
#include "api/compute/matmul.h"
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
    constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
    constexpr uint32_t reps = get_named_compile_time_arg_val("reps");
    constexpr bool compressed = get_named_compile_time_arg_val("compressed") != 0;
    constexpr auto layout = ckernel::CustomMmDestLayout::Default;
    constexpr uint32_t slot_pages = k_block * out_w;
    constexpr uint32_t in0_block_k_tiles = k_block * n_blocks % 8 == 0 ? 8 : k_block * n_blocks % 4 == 0 ? 4 : 2;

    if constexpr (compressed) {
        ckernel::compressed_custom_mm_block_init<false, layout, DST_ACCUM_MODE, true, true>(in_cb, w_cb, out_cb);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(in_cb, w_cb, out_cb);
        if constexpr (mode == 0) {
            matmul_block_init(in_cb, w_cb, false, out_w, row_tiles, k_block);
        } else {
            matmul_block_init(in_cb, w_cb, false, out_w, 1, in0_block_k_tiles);
        }
    }
    cb_wait_front(w_cb, w_pages);
    cb_wait_front(in_cb, in_tiles);
    cb_reserve_back(out_cb, row_tiles * out_w);
    for (uint32_t rep = 0; rep < reps; ++rep) {
        if constexpr (mode == 0) {
            tile_regs_acquire();
            for (uint32_t b = 0; b < n_blocks; ++b) {
                const uint32_t x_index = b * row_tiles * k_block;
                if constexpr (compressed) {
                    ckernel::compressed_custom_mm_block<layout, true>(
                        in_cb,
                        w_cb,
                        meta_addr + b * meta_words * 4,
                        0,
                        k_block,
                        out_w,
                        row_tiles,
                        x_index,
                        b * slot_pages);
                } else {
                    matmul_block_k(
                        in_cb, w_cb, x_index, b * slot_pages, 0, false, out_w, row_tiles, k_block, k_block, out_w);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < row_tiles * out_w; ++t) {
                pack_tile(t, out_cb, t);
            }
            tile_regs_release();
        } else {
            for (uint32_t r = 0; r < row_tiles; ++r) {
                tile_regs_acquire();
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    if constexpr (compressed) {
                        ckernel::compressed_custom_mm_block<layout, true>(
                            in_cb,
                            w_cb,
                            meta_addr + b * meta_words * 4,
                            0,
                            k_block,
                            out_w,
                            1,
                            r + b * k_block * row_tiles,
                            b * slot_pages,
                            row_tiles);
                    } else {
                        for (uint32_t k = 0; k < k_block; ++k) {
                            matmul_block(
                                in_cb,
                                w_cb,
                                r + (b * k_block + k) * row_tiles,
                                b * slot_pages + k * out_w,
                                0,
                                false,
                                out_w,
                                1,
                                in0_block_k_tiles);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < out_w; ++t) {
                    pack_tile(t, out_cb, r * out_w + t);
                }
                tile_regs_release();
            }
        }
    }
    cb_push_back(out_cb, row_tiles * out_w);
    if constexpr (compressed) {
        ckernel::compressed_custom_mm_block_uninit<layout>(out_cb);
    }
}
