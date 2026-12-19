// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prompt_rows.hpp"
#include "api/compute/tilize.h"
#include "shared_width.hpp"
#include "activation.hpp"
#include "api/compute/reconfig_data_format.h"
#ifdef NEMO_FAST_PROMPT_PROJECTION
#include "api/compute/pack_untilize.h"
#endif

namespace projection {
constexpr uint32_t kind = get_compile_time_arg_val(0);
constexpr uint32_t batch = get_compile_time_arg_val(2);
constexpr uint32_t blocks = kind == 0 ? 2 / shared_pairs : 1;
constexpr uint32_t input = 25, weights = 26, tilized = 27, result = 28;
#if defined(NEMO_ASSIST_INPUT) && NEMO_SPLIT_SHARED == 1
// Only the expansion reaches the fast tilize path on these W1 workers.
// Its 24 tiles fit twice in the smaller CB27. Keep the dot shape and
// the logical K order, dropping just the 8 unused pages after each row.
static_assert(kind == 0 && blocks == 1 && batch == 4096 && NEMO_NORM_L1 == 24 && NEMO_W1_PIECES == 4);
constexpr uint32_t tilized_pages = 24;
#else
constexpr uint32_t tilized_pages = 32;
#endif

#ifdef NEMO_PAIR_COLUMNS
// Two adjacent columns use one copy of each K piece. Even and odd
// workers consume disjoint 32-row blocks from each 64-row pair.
inline void paired_columns() {
    static_assert((kind == 24 || kind == 32) && batch == 4096 && NEMO_PROJECTION_PIECES == 4);
    constexpr uint32_t x = 4, second = 27;
    compute_kernel_hw_startup(x, weights, result);
    cb_wait_front(weights, 72);
    cb_wait_front(3, 30);
    cb_wait_front(second, 96);
    for (uint32_t row = 0; row < batch; row += 64) {
        matmul_block_init<true>(x, weights, 0, 1, 1, 96);
        pack_untilize_dest_init<2>(result);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 96; k += 24) {
            cb_wait_front(x, 24);
            for (uint32_t c = 0; c < 2; ++c) {
                const auto w = c ? second : (k < 72 ? weights : 3u);
                const auto index = c || k < 72 ? k : 0u;
                for (uint32_t off = 0; off < 24; off += 8) {
                    matmul_block_k<true>(x, w, off, index + off, c, 0, 1, 1, 96, 8, 1);
                }
            }
            cb_pop_front(x, 24);
        }
        if constexpr (kind == 24) {
            sigmoid_tile_init();
            sigmoid_tile(0);
            sigmoid_tile(1);
        }
        tile_regs_commit();
        cb_reserve_back(result, 2);
        tile_regs_wait();
        pack_untilize_dest<2>(result);
        tile_regs_release();
        cb_push_back(result, 2);
        pack_untilize_uninit(result);
    }
    cb_pop_front(weights, 72);
    cb_pop_front(3, 30);
    cb_pop_front(second, 96);
}
#endif

void run() {
    if (!get_arg_val<uint32_t>(0)) {
#ifdef NEMO_L1_PROJECTION
        compute_kernel_hw_startup(input, weights, tilized);
        fast_tilize_init_with_dt<true>(input, 6, tilized);
        for (uint32_t row = 0; row < batch; row += 32) {
            cb_wait_front(input, 8);
            cb_reserve_back(tilized, 6);
            fast_tilize_block<true>(input, 6, tilized);
            cb_push_back(tilized, 6);
            cb_pop_front(input, 8);
        }
        fast_tilize_uninit<true>(input, tilized, 6);
#endif
        return;
    }
#ifdef NEMO_PAIR_COLUMNS
    paired_columns();
    return;
#endif
    compute_kernel_hw_startup(input, weights, tilized);
    for (uint32_t pass = 0; pass < (kind == 0 ? 3 : 1); ++pass) {
        if (!owns_projection(pass)) {
            continue;
        }
        const uint32_t stripes = pass == 0 ? 3 : 1;
        const uint32_t cols = (kind == 0 ? shared_pairs : 1) * (pass == 0 ? 1 : 3);
        const uint32_t kt = pass == 0 ? 96 : (pass == 1 ? 32 : 24);
#ifdef NEMO_DUAL_EXPERT
        static_assert(kind != 0 && NEMO_PROJECTION_PIECES == 4);
        cb_wait_front(weights, 72);
        cb_wait_front(3, 30);
#else
        cb_wait_front(weights, 96 * shared_pairs);
#endif
        // Only the two L1 projection paths keep the same tiling,
        // matmul and output width for the whole first projection.
#ifdef NEMO_STEADY_PROJECTION
        static_assert(blocks == 1);
        const bool steady = pass == 0;
#else
        [[maybe_unused]] constexpr bool steady = false;
#endif
        for (uint32_t row = 0; row < batch; row += 32 * blocks) {
#ifdef NEMO_SPLIT_EXPAND
            if (pass == 2 && !expansion::owns_block(row)) {
                continue;
            }
#endif
#if defined(NEMO_HIDDEN_L1) && NEMO_SPLIT_SHARED == 2
            // The first two W1 panels are ready. Stage p+2 before
            // consuming the tiles of panel p produced by W1.
            static_assert(kind == 0 && batch == prompt_rows::local && blocks == 1);
            if (pass == 1 && row % hidden_l1::panel == 0 && row + hidden_l1::inputs * hidden_l1::panel < batch) {
                pack_reconfig_data_format(24);
                fast_tilize_init_with_dt<true>(input, 6, 24);
                for (uint32_t j = 0; j < hidden_l1::stripes; ++j) {
                    cb_wait_front(input, 8);
                    cb_reserve_back(24, 6);
                    fast_tilize_block<true>(input, 6, 24);
                    cb_push_back(24, 6);
                    cb_pop_front(input, 8);
                }
                fast_tilize_uninit<true>(input, 24, 6);
            }
#endif
#ifdef NEMO_W1_PIECES
            // The two W1 columns share the same K stripe. Consume it on
            // both columns in DST before releasing the tiler's input.
            if (!pass) {
                static_assert(kind == 0 && blocks == 1 && shared_pairs == 2);
                constexpr uint32_t piece = 96 / NEMO_W1_PIECES;
                static_assert(piece % 8 == 0);
#ifdef NEMO_SHARED_PREFIX
                static_assert(!steady && NEMO_SPLIT_SHARED == 1 && batch == 4096);
                if (row < shared_prefix && row % 128 == 0) {
                    pack_reconfig_data_format(31);
                    fast_tilize_init_with_dt<true>(input, 6, 31);
                    for (uint32_t i = 0; i < 4; ++i) {
                        cb_wait_front(input, 8);
                        cb_reserve_back(31, 6);
                        fast_tilize_block<true>(input, 6, 31);
                        cb_push_back(31, 6);
                        cb_pop_front(input, 8);
                    }
                    fast_tilize_uninit<true>(input, 31, 6);
                }
#endif
                if (!steady || row == 0) {
                    matmul_block_init<true>(tilized, weights, 0, 1, 1, 96);
#if !defined(NEMO_TILED_HIDDEN) && !defined(NEMO_HIDDEN_L1)
                    pack_untilize_dest_init<2>(result);
#endif
                }
                tile_regs_acquire();
                for (uint32_t k = 0; k < 96; k += piece) {
                    cb_wait_front(tilized, piece);
                    for (uint32_t c = 0; c < 2; ++c) {
                        for (uint32_t off = 0; off < piece; off += 8) {
                            matmul_block_k<true>(tilized, weights, off, c * 96 + k + off, c, 0, 1, 1, 96, 8, 1);
                        }
                    }
                    cb_pop_front(tilized, piece);
                }
                tanh_tile_init();
                activate_prompt<32>(0);
                activate_prompt<32>(1);
                tile_regs_commit();
                cb_reserve_back(result, 2);
                tile_regs_wait();
#if defined(NEMO_TILED_HIDDEN) || defined(NEMO_HIDDEN_L1)
                pack_tile(0, result);
                pack_tile(1, result);
#else
                pack_untilize_dest<2>(result);
#endif
                tile_regs_release();
                cb_push_back(result, 2);
#if !defined(NEMO_TILED_HIDDEN) && !defined(NEMO_HIDDEN_L1)
                if (!steady || row + 32 >= batch) {
                    pack_untilize_uninit(result);
                }
#endif
                continue;
            }
#endif
#ifdef NEMO_SHARED_TILES
            // Each shared worker prepares only its 1/32 of the panel.
            // The writer then assembles the K panel in the original order.
            const uint32_t width = 2 * stripes;
            cb_wait_front(input, 8);
            cb_reserve_back(30, 6);
            pack_reconfig_data_format(30);
            fast_tilize_init_with_dt<true>(input, width, 30);
            fast_tilize_block<true>(input, width, 30);
            fast_tilize_uninit<true>(input, 30, width);
            cb_push_back(30, 6);
            cb_pop_front(input, 8);
            cb_wait_front(tilized, 32 * stripes * blocks);
            matmul_block_init<true>(tilized, weights, 0, 1, blocks, 32 * stripes);
            pack_untilize_dest_init<1>(result);
#elif defined(NEMO_L1_PROJECTION)
#ifndef NEMO_PROJECTION_PIECES
            cb_wait_front(tilized, 96);
#endif
            if (!steady || row == 0) {
                matmul_block_init<true>(tilized, weights, 0, 1, 1, 96);
                pack_untilize_dest_init<1>(result);
            }
#else
#ifdef NEMO_STAGE_SHARED
#if defined(NEMO_TILED_HIDDEN) || defined(NEMO_HIDDEN_L1)
            if (pass == 2) {
#else
            if (pass) {
#endif
#endif
                pack_reconfig_data_format(tilized);
#ifdef NEMO_FAST_PROMPT_PROJECTION
#ifdef NEMO_NORM_L1
                // The expansion consumes the first 768 values of a
                // padded row. Preserve the normal 32-page CB stride.
#if defined(NEMO_SPLIT_EXPAND) && NEMO_SPLIT_SHARED == 2
                static_assert(
                    expansion_input == 31 && expansion_pages == NEMO_NORM_L1 && kind == 0 && shared_pairs == 2);
#else
                static_assert(NEMO_SPLIT_SHARED == 1 && kind == 0 && shared_pairs == 2);
#endif
                constexpr uint32_t width = NEMO_NORM_L1;
#else
                constexpr uint32_t width = 32;
#endif
                fast_tilize_init_with_dt<true>(expansion_input, width, tilized);
#else
            tilize_init<true>(input, 32, tilized);
#endif
                for (uint32_t i = 0; i < stripes * blocks; ++i) {
                    cb_wait_front(expansion_input, expansion_pages);
                    cb_reserve_back(tilized, tilized_pages);
#ifdef NEMO_FAST_PROMPT_PROJECTION
                    fast_tilize_block<true>(expansion_input, width, tilized);
#else
                tilize_block<true>(input, 32, tilized);
#endif
                    cb_push_back(tilized, tilized_pages);
                    cb_pop_front(expansion_input, expansion_pages);
                }
#ifdef NEMO_FAST_PROMPT_PROJECTION
                fast_tilize_uninit<true>(expansion_input, tilized, width);
#ifdef NEMO_STAGE_SHARED
            }
#endif
#ifdef NEMO_TILED_HIDDEN
            const uint32_t projection_input = pass == 1 ? 31 : tilized;
#else
                constexpr uint32_t projection_input = tilized;
#endif
            cb_wait_front(projection_input, tilized_pages * stripes * blocks);
            matmul_block_init<true>(projection_input, weights, 0, 1, blocks, 32 * stripes);
#ifdef NEMO_PACK_SHARED
            // W2 and the latent expansion each own two 96-channel
            // groups. Preserve the original dot order within each tile.
            static_assert(kind == 0 && shared_pairs == 2 && blocks == 1);
            if (pass) {
                constexpr uint32_t triplets = 30;
                pack_untilize_dest_init<3>(triplets);
                for (uint32_t c = 0; c < cols; c += 3) {
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < 3; ++j) {
                        for (uint32_t off = 0; off < kt; off += 8) {
                            matmul_block_k<true>(
                                projection_input, weights, off, (c + j) * kt + off, j, 0, 1, 1, 32, 8, 1);
                        }
                    }
                    tile_regs_commit();
                    cb_reserve_back(triplets, 3);
                    tile_regs_wait();
                    pack_untilize_dest<3>(triplets);
                    tile_regs_release();
                    cb_push_back(triplets, 3);
                }
                pack_untilize_uninit(triplets);
                cb_pop_front(projection_input, tilized_pages);
                continue;
            }
#endif
            pack_untilize_dest_init<1>(result);
#else
            tilize_uninit(input, tilized);
            cb_wait_front(tilized, 32 * stripes * blocks);
            matmul_init(tilized, weights);
            pack_reconfig_data_format(result);
#endif
#endif
            for (uint32_t c = 0; c < cols; ++c) {
#ifdef NEMO_PAIRED_SHARED
                // W1 activates each logical column before packing it.
                if (pass == 0 && c) {
                    matmul_block_init<true>(tilized, weights, 0, 1, blocks, 32 * stripes);
                }
#endif
                tile_regs_acquire();
#ifdef NEMO_PROJECTION_PIECES
                // The dot still accumulates all 96 K tiles in order in DST.
                static_assert(kind != 0 && blocks == 1);
                constexpr uint32_t width = 96 / NEMO_PROJECTION_PIECES;
                for (uint32_t begin = 0; begin < 96; begin += width) {
                    cb_wait_front(tilized, width);
                    for (uint32_t off = 0; off < width; off += 8) {
#ifdef NEMO_DUAL_EXPERT
                        const auto buffer = begin < 72 ? weights : 3u;
                        const auto index = begin < 72 ? begin : 0u;
                        matmul_block_k<true>(tilized, buffer, off, index + off, 0, 0, 1, 1, 96, 8, 1);
#else
                        matmul_block_k<true>(tilized, weights, off, begin + off, 0, 0, 1, 1, 96, 8, 1);
#endif
                    }
                    cb_pop_front(tilized, width);
                }
#else
                for (uint32_t off = 0; off < kt; off += 8) {
#ifdef NEMO_FAST_PROMPT_PROJECTION
                    matmul_block_k<true>(tilized, weights, off, c * kt + off, 0, 0, 1, blocks, 32 * stripes, 8, 1);
#else
                    for (uint32_t n = 0; n < 8; ++n) {
                        for (uint32_t i = 0; i < blocks; ++i) {
                            matmul_tiles(tilized, weights, i * 32 * stripes + off + n, c * kt + off + n, i);
                        }
                    }
#endif
                }
#endif
                if constexpr (kind == 24) {
                    sigmoid_tile_init();
                    sigmoid_tile(0);
                }
                if constexpr (kind == 0) {
                    if (pass == 0) {
                        for (uint32_t i = 0; i < blocks; ++i) {
#ifdef NEMO_PROMPT_ACTIVATION
                            tanh_tile_init();
                            activate_prompt<32>(i);
#else
                            binop_with_scalar_tile_init();
                            mul_unary_tile(i, 0x3d800000);
                            tanh_tile_init();
                            tanh_tile(i);
                            relu_tile_init();
                            relu_tile(i);
                            mul_binary_tile_init();
                            mul_binary_tile(i, i, i);
                            binop_with_scalar_tile_init();
                            mul_unary_tile(i, 0x43800000);
#endif
                        }
                    }
                }
                tile_regs_commit();
                cb_reserve_back(result, blocks);
                tile_regs_wait();
#ifdef NEMO_FAST_PROMPT_PROJECTION
                pack_untilize_dest<1>(result, blocks);
#else
                for (uint32_t i = 0; i < blocks; ++i) {
                    pack_tile(i, result);
                }
#endif
                tile_regs_release();
                cb_push_back(result, blocks);
            }
#ifdef NEMO_FAST_PROMPT_PROJECTION
            if (!steady || row + 32 >= batch) {
                pack_untilize_uninit(result);
            }
#endif
#ifndef NEMO_PROJECTION_PIECES
            cb_pop_front(tilized, 32 * stripes * blocks);
#endif
        }
#ifdef NEMO_DUAL_EXPERT
        cb_pop_front(weights, 72);
        cb_pop_front(3, 30);
#else
        cb_pop_front(weights, 96 * shared_pairs);
#endif
    }
}
}  // namespace projection
