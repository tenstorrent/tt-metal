// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Strided reduce-scatter COMPUTE kernel, Metal 2.0. The fused minimal_matmul_strided_reduce_scatter_async still uses
 * minimal_ring_reduction.cpp.
 *
 * Active only during ring steps 1 .. ring_size-1 (skips step 0, where the reader sends tiles directly to the writer
 * via reader_output). Adds input and intermediate and pushes the result to compute_output for the writer to forward
 * or write.
 */

#include <cstdint>
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "strided_ring_reduce_scatter_common.hpp"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Compile-time arguments (must match reader/writer on same device)
    constexpr uint32_t input_dfb = dfb::input;
    constexpr uint32_t intermediate_dfb = dfb::intermediate;
    constexpr uint32_t output_dfb = dfb::compute_output;
    constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);
    constexpr uint32_t ring_size = get_arg(args::ring_size);
    constexpr uint32_t num_workers = get_arg(args::num_workers);
    constexpr uint32_t input_tensor_B = get_arg(args::input_tensor_B);
    constexpr uint32_t mm_block_ht = get_arg(args::mm_block_ht);
    constexpr uint32_t mm_cores_y = get_arg(args::mm_cores_y);
    constexpr uint32_t chunk_width_in_tiles = get_arg(args::chunk_width_in_tiles);
    constexpr uint32_t chunks_per_mm_N_full_block = get_arg(args::chunks_per_mm_N_full_block);
    constexpr uint32_t slice_Wt = get_arg(args::slice_Wt);
    constexpr uint32_t mm_N_full_block_wt = get_arg(args::mm_N_full_block_wt);

    const bool direction = get_arg(args::direction);
    const uint32_t worker_id = get_arg(args::worker_id);
    const uint32_t slice_Ht = get_arg(args::slice_Ht);
    const uint32_t my_chip_id = get_arg(args::my_chip_id);

    // Same split as reader and writer.
    const uint32_t slice_Ht_per_core = ttnn::runtime_length::div_up(slice_Ht, mm_cores_y);
    const uint32_t mm_M_unit_blocks_per_core = ttnn::runtime_length::div_up(slice_Ht_per_core, mm_block_ht);

    const uint32_t batch_size = input_tensor_B;
    const uint32_t last_mm_core_idx = mm_cores_y - 1;
    const uint32_t effective_worker_id = worker_id + (direction ? num_workers : 0);
    const uint32_t effective_advance_by_tiles = 2 * num_workers;

    DataflowBuffer dfb_in(dfb::input);
    DataflowBuffer dfb_intermediate(dfb::intermediate);
    DataflowBuffer dfb_out(dfb::compute_output);

    compute_kernel_hw_startup(input_dfb, intermediate_dfb, output_dfb);
    add_init(input_dfb, intermediate_dfb, false);

    for (uint32_t b = 0; b < batch_size; b++) {
        for (uint32_t m_block_iter = 0; m_block_iter < mm_M_unit_blocks_per_core; m_block_iter++) {
            const uint32_t current_mm_block_ht =
                get_current_mm_block_ht(m_block_iter, mm_M_unit_blocks_per_core, mm_block_ht, slice_Ht_per_core);
            for (uint32_t chunk_idx = 0; chunk_idx < chunks_per_mm_N_full_block; chunk_idx++) {
                const uint32_t effective_chunk_width_in_tiles =
                    get_effective_chunk_width_in_tiles(chunk_idx, chunk_width_in_tiles, mm_N_full_block_wt);
                const uint32_t effective_subchunk_size = current_mm_block_ht * effective_chunk_width_in_tiles;
                // Hoist the (run-invariant) divisions out of the tile advance.
                const auto steps_worker = decompose_tile_advance(
                    effective_worker_id, effective_subchunk_size, effective_chunk_width_in_tiles);

                // Same slice_idx pattern as the reader, but starting at i=1 (skipping
                // the read-only i=0 pass that the compute kernel does not participate in).
                int32_t slice_idx = direction ? my_chip_id - 1 : my_chip_id + 1;
                slice_idx += direction ? -1 : 1;
                for (uint32_t i = 1; i < ring_size; i++) {
                    const uint32_t actual_slice_idx = wrap_slice_idx(slice_idx, direction, ring_size);
                    const uint32_t mm_N_full_blocks_per_slice =
                        get_slice_N_block_info(actual_slice_idx, slice_Wt, mm_N_full_block_wt).first;

                    for (uint32_t chunk_piece_idx = 0; chunk_piece_idx < mm_N_full_blocks_per_slice;
                         chunk_piece_idx++) {
                        uint32_t tile_row_in_mm_M_unit_block = 0;
                        uint32_t chunk_col_in_tiles = 0;
                        uint32_t mm_core_idx = 0;

                        get_next_tile_coordinates(
                            tile_row_in_mm_M_unit_block,
                            chunk_col_in_tiles,
                            mm_core_idx,
                            steps_worker,
                            effective_chunk_width_in_tiles,
                            current_mm_block_ht);
                        uint32_t tiles_to_read = how_many_tiles_to_read_formula(
                            tile_row_in_mm_M_unit_block,
                            chunk_col_in_tiles,
                            mm_core_idx,
                            effective_advance_by_tiles,
                            last_mm_core_idx,
                            effective_subchunk_size,
                            effective_chunk_width_in_tiles);

                        while (tiles_to_read > 0) {
                            const uint32_t tiles_to_read_in_this_step = std::min(tiles_to_read, tile_granularity);
                            tiles_to_read -= tiles_to_read_in_this_step;

                            // Normal ring accumulation step: acc = input + intermediate
                            dfb_in.wait_front(tile_granularity);
                            dfb_intermediate.wait_front(tile_granularity);

                            tile_regs_acquire();
                            for (uint32_t tile_id = 0; tile_id < tiles_to_read_in_this_step; tile_id++) {
                                add_tiles(input_dfb, intermediate_dfb, tile_id, tile_id, tile_id);
                            }
                            tile_regs_commit();

                            dfb_in.pop_front(tile_granularity);
                            dfb_intermediate.pop_front(tile_granularity);

                            dfb_out.reserve_back(tile_granularity);
                            tile_regs_wait();
                            for (uint32_t tile_id = 0; tile_id < tiles_to_read_in_this_step; tile_id++) {
                                pack_tile(tile_id, output_dfb);
                            }
                            tile_regs_release();
                            dfb_out.push_back(tile_granularity);
                        }
                    }
                    slice_idx += direction ? -1 : 1;
                }
            }
        }
    }
}
