// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Strided reduce-scatter READER kernel, Metal 2.0. The fused minimal_matmul_strided_reduce_scatter_async still uses
 * minimal_ring_strided_reduce_scatter_async_reader.cpp.
 *
 * For each chunk, iterates over ring_size ring steps (i = 0 .. ring_size-1):
 *
 *   Step i=0: loads tiles from the input tensor into reader_output, which
 *             the writer sends directly to the neighboring device (no reduction).
 *
 *   Steps i>0: waits for the "intermediate ready" semaphore from the previous
 *              device, then loads the local input slice into dfb input and the
 *              intermediate buffer into dfb intermediate. The compute kernel
 *              reduces these and the writer forwards or writes the result.
 *
 * Tiles are assigned to workers in interleaved row-major order within the chunk's
 * strided layout. Forward and backward workers share the tile space by offsetting
 * their starting positions (effective_worker_id) and striding by
 * effective_advance_by_tiles = 2 * num_workers.
 *
 * Note: strided reduce-scatter only supports scattering on dim 3
 * Also, only one channel is supported for now.
 * This can be relaxed if needed but is omitted to avoid nested loops.
 */

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/core_local_mem.h"
#include <cstdint>
#include "strided_ring_reduce_scatter_common.hpp"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t num_workers = get_arg(args::num_workers);
constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);
constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t input_tensor_B = get_arg(args::input_tensor_B);
constexpr uint32_t input_tensor_Wt = get_arg(args::input_tensor_Wt);
constexpr uint32_t slice_C = get_arg(args::slice_C);
constexpr uint32_t slice_Wt = get_arg(args::slice_Wt);
constexpr uint32_t mm_block_ht = get_arg(args::mm_block_ht);
constexpr uint32_t mm_cores_y = get_arg(args::mm_cores_y);
constexpr uint32_t mm_N_full_block_wt = get_arg(args::mm_N_full_block_wt);
constexpr uint32_t chunk_width_in_tiles = get_arg(args::chunk_width_in_tiles);
constexpr uint32_t chunks_per_mm_N_full_block = get_arg(args::chunks_per_mm_N_full_block);

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////

    Noc noc_obj;
    DataflowBuffer dfb_input(dfb::input);
    DataflowBuffer dfb_intermediate(dfb::intermediate);
    DataflowBuffer dfb_reader_output(dfb::reader_output);

    const bool direction = get_arg(args::direction);  // 1 is forward, 0 is backward
    const uint32_t worker_id = get_arg(args::worker_id);
    const uint32_t slice_Ht = get_arg(args::slice_Ht);
    const uint32_t my_chip_id = get_arg(args::my_chip_id);

    GlobalSemaphore out_ready_sem =
        direction ? GlobalSemaphore(global_sem::out_ready_forward) : GlobalSemaphore(global_sem::out_ready_backward);

    const auto input_accessor = TensorAccessor(tensor::input);
    const auto intermediate_accessor = TensorAccessor(tensor::intermediate);

    // Same split as the matmul's in0 kernels: equal rows per MM core, whole M blocks per core.
    const uint32_t slice_Ht_per_core = ttnn::runtime_length::div_up(slice_Ht, mm_cores_y);
    const uint32_t mm_M_unit_blocks_per_core = ttnn::runtime_length::div_up(slice_Ht_per_core, mm_block_ht);
    const uint32_t input_batch_num_pages = slice_C * slice_Ht * input_tensor_Wt;

    /**
    Iterate over chunks in the row-major order and reduce-scatter each chunk, one by one.
    In particular, for each chunk, perform a full ring reduce-scatter iteration before going to the next one.
    Note that each chunk can be composed of multiple pieces if mm_N_full_blocks_per_slice > 1.
    */
    const uint32_t batch_size = input_tensor_B;
    const uint32_t last_mm_core_idx = mm_cores_y - 1;
    // Use actual row count per core (not padded), so coordinates_to_slice_coordinates
    // produces correct absolute row offsets across MM cores.
    const uint32_t tiles_ht_per_core = slice_Ht_per_core;

    // Each worker handles every 'effective_advance_by_tiles'-th tile, starting from offset 'effective_worker_id'.
    const uint32_t effective_worker_id = worker_id + (direction ? num_workers : 0);
    const uint32_t effective_advance_by_tiles = 2 * num_workers;

    // Snapshot the semaphore's value at startup
    uint32_t out_ready_sem_target = 0;

    for (uint32_t b = 0; b < batch_size; b++) {
        const uint32_t batch_offset = input_batch_num_pages * b;

        for (uint32_t m_block_iter = 0; m_block_iter < mm_M_unit_blocks_per_core; m_block_iter++) {
            const uint32_t current_mm_block_ht =
                get_current_mm_block_ht(m_block_iter, mm_M_unit_blocks_per_core, mm_block_ht, slice_Ht_per_core);
            for (uint32_t chunk_idx = 0; chunk_idx < chunks_per_mm_N_full_block; chunk_idx++) {
                const uint32_t effective_chunk_width_in_tiles =
                    get_effective_chunk_width_in_tiles(chunk_idx, chunk_width_in_tiles, mm_N_full_block_wt);
                const uint32_t effective_subchunk_size = current_mm_block_ht * effective_chunk_width_in_tiles;
                // Hoist the (run-invariant) divisions out of the per-tile advance.
                const auto steps_worker = decompose_tile_advance(
                    effective_worker_id, effective_subchunk_size, effective_chunk_width_in_tiles);
                const auto steps_advance = decompose_tile_advance(
                    effective_advance_by_tiles, effective_subchunk_size, effective_chunk_width_in_tiles);
                int32_t slice_idx = direction ? my_chip_id - 1 : my_chip_id + 1;

                // Run a full bidirectional ring reduce-scatter for the current chunk.
                // i=0: read input -> reader_output (writer forwards to neighbor, no compute).
                // i>0: read input -> input, read intermediate -> intermediate (compute reduces).
                for (uint32_t i = 0; i < ring_size; i++) {
                    const bool do_reduce = i != 0;
                    auto& dfb_in0 = do_reduce ? dfb_input : dfb_reader_output;
                    const uint32_t actual_slice_idx = wrap_slice_idx(slice_idx, direction, ring_size);

                    const auto [mm_N_full_blocks_per_slice, cols_before_actual_slice] =
                        get_slice_N_block_info(actual_slice_idx, slice_Wt, mm_N_full_block_wt);
                    // Wait for the neighboring device's writer to signal that it has finished
                    // writing this chunk's tiles into our intermediate buffer.
                    if (do_reduce) {
                        out_ready_sem.wait_min(out_ready_sem_target + 1);
                        out_ready_sem_target++;
                    }

                    for (uint32_t chunk_piece_idx = 0; chunk_piece_idx < mm_N_full_blocks_per_slice;
                         chunk_piece_idx++) {
                        uint32_t tile_row_in_mm_M_unit_block = 0;
                        uint32_t chunk_col_in_tiles = 0;
                        uint32_t mm_core_idx = 0;
                        // Get the first tile coordinates for the current chunk piece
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

                            dfb_in0.reserve_back(tile_granularity);
                            uint32_t l1_write_addr = dfb_in0.get_write_ptr();
                            uint32_t intermediate_l1_write_addr;
                            if (do_reduce) {
                                dfb_intermediate.reserve_back(tile_granularity);
                                intermediate_l1_write_addr = dfb_intermediate.get_write_ptr();
                            }

                            for (uint32_t j = 0; j < tiles_to_read_in_this_step; ++j) {
                                const auto [slice_row, slice_col] = coordinates_to_slice_coordinates(
                                    tile_row_in_mm_M_unit_block,
                                    chunk_col_in_tiles,
                                    mm_core_idx,
                                    chunk_piece_idx,
                                    m_block_iter,
                                    chunk_idx,
                                    mm_N_full_block_wt,
                                    tiles_ht_per_core,
                                    mm_block_ht,
                                    chunk_width_in_tiles);

                                if (slice_row < slice_Ht && slice_col >= cols_before_actual_slice &&
                                    slice_col < cols_before_actual_slice + slice_Wt) {
                                    const uint32_t col_in_slice = slice_col - cols_before_actual_slice;
                                    const uint32_t global_tile_idx = slice_coordinates_to_global_tile_index(
                                        slice_row, col_in_slice, actual_slice_idx, slice_Wt, input_tensor_Wt);
                                    const uint32_t input_tile_id = global_tile_idx + batch_offset;
                                    noc_obj.async_read(
                                        input_accessor,
                                        CoreLocalMem<uint8_t>(l1_write_addr),
                                        page_size,
                                        {.page_id = input_tile_id},
                                        {});
                                    if (do_reduce) {
                                        noc_obj.async_read(
                                            intermediate_accessor,
                                            CoreLocalMem<uint8_t>(intermediate_l1_write_addr),
                                            page_size,
                                            {.page_id = global_tile_idx},
                                            {});
                                    }
                                }
                                // Always advance: DFB entry i corresponds to iteration tile i,
                                // so the writer can find valid tile data at the correct packet slot.
                                l1_write_addr += page_size;
                                if (do_reduce) {
                                    intermediate_l1_write_addr += page_size;
                                }

                                get_next_tile_coordinates(
                                    tile_row_in_mm_M_unit_block,
                                    chunk_col_in_tiles,
                                    mm_core_idx,
                                    steps_advance,
                                    effective_chunk_width_in_tiles,
                                    current_mm_block_ht);
                            }
                            noc_obj.async_read_barrier();
                            dfb_in0.push_back(tile_granularity);
                            if (do_reduce) {
                                dfb_intermediate.push_back(tile_granularity);
                            }
                        }
                    }
                    // Move to the next slice
                    slice_idx += direction ? -1 : 1;
                }
            }
        }
        // No per-batch reset: a local reset races the writer's monotonic fabric atomic-inc
        // (lost signal). Target grows across batches; reset once at kernel exit. See #50793.
    }

    // Explicit cleanup: guarantee the semaphore is 0 when this kernel exits
    out_ready_sem.set(0);
}
