// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Untilize compute of the untilize regimes (R1 staged_reorder, R3 packer_untilize, R4
// sharded_in_place): untilize_block.
//
// cb_tile_window (tile pages, reader -> compute) -> unpack -> pack-untilize -> cb_row_block (tile
// pages, compute -> writer): per block, moved_tile_rows tile-rows of block_cols_tiles tiles, each
// landing as 32 rows of block_cols_tiles * 64 B, the row stage the shared row-block writer expects.
// R3/R4 unpack bfp8 to bf16. R1's CBs are UInt16 views of bf16 bytes, so unpack, MOVA2D and pack move
// 16-bit integers and every bf16 pattern comes out bit-identical (compute_kernel_hw_startup also keeps
// the Src zero flag disabled for a UInt16 operand).
// The walk is the reader's and the writer's, so all three kernels agree on every block's page count.
// Pack-untilize init/uninit run once per kernel.
//
// r1_graded_edges (G6_UNTILIZE_LIVE, R1 only): a block narrower or shorter than the nominal block still
// moves the nominal pages through both CBs (ring-wrap rule), but only its live part is untilized: its
// block.rows tile-rows, and of a block wider than one DEST section (the helper's block-based path, sub-
// blocks of sub_w tiles) only the sub-blocks that hold one of its block.cols live tiles. The rest is
// waited/popped and reserved/pushed without an unpack or a pack: the writer never writes those rows or
// bytes. Helper bypassed: compute_kernel_lib::untilize (it untilizes every tile of every pushed tile-row);
// the live sub-block loop is its block-based path with a runtime sub-block count.
// Zones (G6_STAGE_ZONES builds only): one per block around the helper, which waits on cb_tile_window and
// reserves cb_row_block itself, so the unpack thread's number includes the wait for the reader and the
// pack thread's the wait for the writer.

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_zones.hpp"

using namespace g6_to_layout;
namespace ucfg = compute_kernel_lib::untilize_config;

#ifndef G6_UNTILIZE_LIVE
#define G6_UNTILIZE_LIVE 0
#endif

void kernel_main() {
    constexpr uint32_t cb_tile_window = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(Geometry::next_ct_arg + 1);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t block_cols_tiles = Geometry::block_cols_tiles;

    compute_kernel_hw_startup(cb_tile_window, cb_row_block);
    compute_kernel_lib::untilize_init<block_cols_tiles, cb_tile_window, cb_row_block>();

    CoreBlocks<sharded> blocks;
    Block block;
    G6_ZONE("g6_untilize_compute");
#if G6_UNTILIZE_LIVE
    using dispatch = compute_kernel_lib::UntilizeDispatchConfig<block_cols_tiles, cb_tile_window, cb_row_block>;
    static_assert(!dispatch::use_fast, "R1's UInt16 CBs never take the fast untilize");
    constexpr uint32_t sub_w = dispatch::sub_block_width;
    constexpr uint32_t num_sub = dispatch::num_sub_blocks;
    DataflowBuffer in_dfb(cb_tile_window);
    DataflowBuffer out_dfb(cb_row_block);
    while (blocks.next(block)) {
        G6_ZONE("untilize_block");
        const uint32_t live_sub = (block.cols + sub_w - 1) / sub_w;
        for (uint32_t r = 0; r < block.rows; ++r) {
            out_dfb.reserve_back(block_cols_tiles);
            for (uint32_t b = 0; b < live_sub; ++b) {
                in_dfb.wait_front(sub_w);
                pack_untilize_block<sub_w, block_cols_tiles>(cb_tile_window, 1, cb_row_block, b);
                in_dfb.pop_front(sub_w);
            }
            if (live_sub < num_sub) {
                const uint32_t dead = (num_sub - live_sub) * sub_w;
                in_dfb.wait_front(dead);
                in_dfb.pop_front(dead);
            }
            out_dfb.push_back(block_cols_tiles);
        }
        const uint32_t dead_rows = moved_tile_rows<sharded>(block) - block.rows;
        if (dead_rows != 0) {
            const uint32_t dead = dead_rows * block_cols_tiles;
            in_dfb.wait_front(dead);
            in_dfb.pop_front(dead);
            out_dfb.reserve_back(dead);
            out_dfb.push_back(dead);
        }
    }
#else
    while (blocks.next(block)) {
        G6_ZONE("untilize_block");
        compute_kernel_lib::untilize<
            block_cols_tiles,
            cb_tile_window,
            cb_row_block,
            ucfg::InitUninitMode::Neither,
            ucfg::WaitMode::WaitBlock,
            ucfg::ReconfigureRegisterDatatypeMode::NoReconfigure>(moved_tile_rows<sharded>(block));
    }
#endif

    compute_kernel_lib::untilize_uninit<block_cols_tiles, cb_tile_window, cb_row_block>();
}
