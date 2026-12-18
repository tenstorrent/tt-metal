// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * Reads LayerNorm inputs, gathered stats, optional gamma/beta, and epsilon from interleaved DRAM.
 * LayerNorm-only; Welford-only; non-sharded; no 2D variants.
 */

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/tile_constants.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "api/debug/assert.h"
#include "api/debug/dprint.h"
#include "experimental/kernel_args.h"

// Reads a single row from DRAM and broadcasts it to all rows in a tile.
// For TILE layout: read row 0 from face 0&1, copy to face 2&3
// For ROW_MAJOR layout: read row from DRAM, copy within L1 to face 2&3
template <uint32_t is_row_major, uint32_t element_size, typename Accessor, typename DFB>
void async_read_row_to_tile(
    const Noc& noc, const Accessor& src, uint32_t src_page_id, const DFB& dst, uint32_t dst_offset);

void kernel_main() {
    const Noc noc;
    DataflowBuffer dfb_inp(dfb::inp);
    DataflowBuffer dfb_stats(dfb::stats);
#ifdef FUSE_GAMMA
    DataflowBuffer dfb_gamma(dfb::gamma);
#endif
#ifdef FUSE_BETA
    DataflowBuffer dfb_beta(dfb::beta);
#endif
    DataflowBuffer dfb_eps(dfb::eps);

    const uint32_t src0_tile_bytes = dfb_inp.get_tile_size();
    const uint32_t stats_tile_bytes = dfb_stats.get_tile_size();

    constexpr uint32_t block_size = get_arg(args::block_size);
    constexpr uint32_t stats_tiles_cols = get_arg(args::stats_tiles_cols);
    constexpr uint32_t gamma_is_row_major = get_arg(args::gamma_is_row_major);
    constexpr uint32_t beta_is_row_major = get_arg(args::beta_is_row_major);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t gamma_element_size = get_arg(args::gamma_element_size);
    constexpr uint32_t beta_element_size = get_arg(args::beta_element_size);
    constexpr uint32_t gamma_is_batched = get_arg(args::gamma_is_batched);
    constexpr uint32_t beta_is_batched = get_arg(args::beta_is_batched);
    constexpr uint32_t gamma_batch_stride_tiles = get_arg(args::gamma_batch_stride_tiles);
    constexpr uint32_t beta_batch_stride_tiles = get_arg(args::beta_batch_stride_tiles);
    constexpr uint32_t Ht = get_arg(args::Ht);
    // Batched gamma/beta hold one row per dim[-3] entry and broadcast over the outer dims.
    constexpr uint32_t num_affine_batches = get_arg(args::num_affine_batches);

    const uint32_t tile_row_start = get_arg(args::tile_row_start);
    const uint32_t tile_row_end = get_arg(args::tile_row_end);
    const uint32_t eps = get_arg(args::eps);
    generate_bcast_col_scalar(dfb_eps, eps);

    const auto src_a = TensorAccessor(tensor::src);
    const auto src_stats = TensorAccessor(tensor::stats);

#ifdef FUSE_GAMMA
    const auto addrg = TensorAccessor(tensor::gamma);
    const uint32_t gamma_tile_bytes = dfb_gamma.get_tile_size();
#endif
#ifdef FUSE_BETA
    const auto addrb = TensorAccessor(tensor::beta);
    const uint32_t beta_tile_bytes = dfb_beta.get_tile_size();
#endif

    // Track the current batch for batched gamma/beta
    // batch_idx = tile_row / Ht (Ht = tile rows per sequence position in NC dimension)
    uint32_t current_gamma_batch = tile_row_start / Ht;
    uint32_t current_beta_batch = tile_row_start / Ht;
    bool gamma_loaded_for_batch = false;
    bool beta_loaded_for_batch = false;

    for (uint32_t tile_row = tile_row_start; tile_row < tile_row_end; tile_row++) {
        uint32_t stats_tile_idx = tile_row * stats_tiles_cols;
        dfb_stats.reserve_back(stats_tiles_cols);
        DPRINT("reserve_back stats on tile_row: {}\n", tile_row);
        uint32_t stats_wr_offset = 0;
        for (uint32_t st = 0; st < stats_tiles_cols; ++st) {
            noc.async_read(
                src_stats,
                dfb_stats,
                src_stats.get_aligned_page_size(),
                {.page_id = stats_tile_idx},
                {.offset_bytes = stats_wr_offset});
            stats_wr_offset += stats_tile_bytes;
            stats_tile_idx++;
        }
        noc.async_read_barrier();
        dfb_stats.push_back(stats_tiles_cols);

        // Check if we've switched to a new batch
        uint32_t batch_idx = tile_row / Ht;

#ifdef FUSE_GAMMA
        bool need_new_gamma = false;
        if constexpr (gamma_is_batched) {
            if (batch_idx != current_gamma_batch || !gamma_loaded_for_batch) {
                need_new_gamma = true;
                current_gamma_batch = batch_idx;
            }
        } else {
            // Non-batched: only load on first tile_row
            need_new_gamma = (tile_row == tile_row_start);
        }
#endif
#ifdef FUSE_BETA
        bool need_new_beta = false;
        if constexpr (beta_is_batched) {
            if (batch_idx != current_beta_batch || !beta_loaded_for_batch) {
                need_new_beta = true;
                current_beta_batch = batch_idx;
            }
        } else {
            // Non-batched: only load on first tile_row
            need_new_beta = (tile_row == tile_row_start);
        }
#endif

        // Loop tiles in blocks of block_size
        uint32_t input_tile_idx = tile_row * Wt;
        for (uint32_t col_tile = 0; col_tile < Wt; col_tile += block_size) {
            // Input
            dfb_inp.reserve_back(block_size);
            DPRINT("reserve_back input on tile_row: {} col_tile: {}\n", tile_row, col_tile);
            uint32_t inp_wr_offset = 0;
            for (uint32_t i = 0; i < block_size && col_tile + i < Wt; i++) {
                noc.async_read(
                    src_a,
                    dfb_inp,
                    src_a.get_aligned_page_size(),
                    {.page_id = input_tile_idx},
                    {.offset_bytes = inp_wr_offset});
                inp_wr_offset += src0_tile_bytes;
                input_tile_idx++;
            }
            noc.async_read_barrier();
            dfb_inp.push_back(block_size);

#ifdef FUSE_GAMMA
            if (need_new_gamma) {
                // Read in gamma block-by-block for this batch
                dfb_gamma.reserve_back(block_size);
                DPRINT("reserve_back gamma on tile_row: {} col_tile: {} batch: {}\n", tile_row, col_tile, batch_idx);
                uint32_t l1_write_offset_g = 0;
                // Calculate tile offset for this batch
                uint32_t gamma_batch_offset =
                    gamma_is_batched ? ((batch_idx % num_affine_batches) * gamma_batch_stride_tiles) : 0;
                for (uint32_t i = 0; i < block_size && col_tile + i < Wt; i++) {
                    async_read_row_to_tile<gamma_is_row_major, gamma_element_size>(
                        noc, addrg, gamma_batch_offset + col_tile + i, dfb_gamma, l1_write_offset_g);
                    l1_write_offset_g += gamma_tile_bytes;
                }
                noc.async_read_barrier();
                dfb_gamma.push_back(block_size);
            }
#endif
#ifdef FUSE_BETA
            if (need_new_beta) {
                // Read in beta block-by-block for this batch
                dfb_beta.reserve_back(block_size);
                DPRINT("reserve_back beta on tile_row: {} col_tile: {} batch: {}\n", tile_row, col_tile, batch_idx);
                uint32_t l1_write_offset_b = 0;
                // Calculate tile offset for this batch
                uint32_t beta_batch_offset =
                    beta_is_batched ? ((batch_idx % num_affine_batches) * beta_batch_stride_tiles) : 0;
                for (uint32_t i = 0; i < block_size && col_tile + i < Wt; i++) {
                    async_read_row_to_tile<beta_is_row_major, beta_element_size>(
                        noc, addrb, beta_batch_offset + col_tile + i, dfb_beta, l1_write_offset_b);
                    l1_write_offset_b += beta_tile_bytes;
                }
                noc.async_read_barrier();
                dfb_beta.push_back(block_size);
            }
#endif
        }

#ifdef FUSE_GAMMA
        if (need_new_gamma) {
            gamma_loaded_for_batch = true;
        }
#endif
#ifdef FUSE_BETA
        if (need_new_beta) {
            beta_loaded_for_batch = true;
        }
#endif
    }
}

// Reads a single row (32 elements) from DRAM and places it in tile format for row broadcast.
// Tile memory layout: Face 0 (256 elems), Face 1 (256 elems), Face 2 (256 elems), Face 3 (256 elems)
// For row broadcast, we read the first row and copy it to the position for faces 2&3.
template <uint32_t is_row_major, uint32_t element_size, typename Accessor, typename DFB>
void async_read_row_to_tile(
    const Noc& noc, const Accessor& src, uint32_t src_page_id, const DFB& dst, uint32_t dst_offset) {
    // Byte sizes for tile layout
    constexpr uint32_t face_row_bytes = tt::constants::FACE_WIDTH * element_size;  // 16 elements per row
    constexpr uint32_t tile_row_bytes = tt::constants::TILE_WIDTH * element_size;  // 32 elements per row
    constexpr uint32_t single_face_bytes = tt::constants::FACE_HW * element_size;  // 16*16 = 256 elements

    // Read row 0 into face 0 (first 32 elements of the tile)
    noc.async_read(src, dst, tile_row_bytes, {.page_id = src_page_id}, {.offset_bytes = dst_offset});

    if constexpr (is_row_major == 0) {  // TILE layout
        // For TILE layout, face 1 row 0 is at offset single_face_bytes in DRAM, read it
        noc.async_read(
            src,
            dst,
            face_row_bytes,
            {.page_id = src_page_id, .offset_bytes = single_face_bytes},
            {.offset_bytes = dst_offset + single_face_bytes});
    } else if constexpr (is_row_major == 1) {  // ROW_MAJOR layout
        // For ROW_MAJOR, source is 1D row, copy the data we read to face 1 position
        noc.async_read_barrier();
        noc.async_read(
            CoreLocalMem<uint32_t>(dst.get_write_ptr()),
            dst,
            face_row_bytes,
            {.offset_bytes = dst_offset + face_row_bytes},
            {.offset_bytes = dst_offset + single_face_bytes});
    } else {
        static_assert(is_row_major == 0 || is_row_major == 1, "Layout must be ROW_MAJOR (1) or TILE (0)");
    }
}
