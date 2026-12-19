// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Strided reduce-scatter COMPUTE kernel.
 *
 * Active only during ring steps 1 .. ring_size-1 (skips step 0, where the
 * reader sends tiles directly to the writer via reader_output_cb).
 *
 * Normal reduction (steps 1 .. ring_size-2, and ring_size-1 without addcmul):
 *   Waits for input_cb and intermediate_cb from the reader, performs element-wise
 *   addition (acc = input + intermediate), and pushes the result to output_cb
 *   for the writer to forward or write.
 *
 * When FUSE_RS_ADDCMUL is enabled, the final ring step (i = ring_size-1) fuses
 * an addcmul operation: output = a + scalar * (input + intermediate) * b.
 */

#include <cstdint>
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/dprint.h"
#include "strided_ring_reduce_scatter_common.hpp"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#include "ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/kernels/strided_reduce_scatter_runtime_args.hpp"

void kernel_main() {
    // Compile-time arguments (must match reader/writer on same device)
    constexpr uint32_t input_cb = get_compile_time_arg_val(0);
    constexpr uint32_t intermediate_cb = get_compile_time_arg_val(1);
    constexpr uint32_t output_cb = get_compile_time_arg_val(2);
    constexpr uint32_t tile_granularity = get_compile_time_arg_val(3);
    constexpr uint32_t ring_size = get_compile_time_arg_val(4);
    constexpr uint32_t input_tensor_B = get_compile_time_arg_val(5);
    constexpr uint32_t mm_block_ht = get_compile_time_arg_val(6);
    constexpr uint32_t mm_cores_y = get_compile_time_arg_val(7);
    constexpr uint32_t chunk_width_in_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t chunks_per_mm_N_full_block = get_compile_time_arg_val(9);
    constexpr uint32_t slice_Wt = get_compile_time_arg_val(10);
    constexpr uint32_t mm_N_full_block_wt = get_compile_time_arg_val(11);

#ifdef FUSE_RS_ADDCMUL
    constexpr uint32_t addcmul_temp_cb = get_compile_time_arg_val(12);
    constexpr uint32_t addcmul_a_cb = get_compile_time_arg_val(13);
    constexpr uint32_t addcmul_b_cb = get_compile_time_arg_val(14);
#endif

    uint32_t arg_idx = 0;
    const bool direction = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t worker_id = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_workers = get_arg_val<uint32_t>(arg_idx++);

    // The row count (and the addcmul scalar) are common runtime args; same split as reader and writer.
    namespace Crta = ttnn::experimental::ccl::strided_reduce_scatter_common_args;
    const uint32_t slice_Ht = get_common_arg_val<uint32_t>(Crta::Reduce::slice_Ht);
    const uint32_t my_chip_id = get_common_arg_val<uint32_t>(Crta::Reduce::my_chip_id);
#ifdef FUSE_RS_ADDCMUL
    const uint32_t fused_ternary_scalar_uint = get_common_arg_val<uint32_t>(Crta::Reduce::addcmul_scalar);
#endif
    const uint32_t slice_Ht_per_core = ttnn::runtime_length::div_up(slice_Ht, mm_cores_y);
    const uint32_t mm_M_unit_blocks_per_core = ttnn::runtime_length::div_up(slice_Ht_per_core, mm_block_ht);
#ifdef RS_SCATTER_ROWS
    // Row scatter: each slice is slice_Ht / ring_size rows of the full width (slice_Wt), from every N block.
    const uint32_t rows_per_slice = slice_Ht / ring_size;
    constexpr uint32_t mm_N_full_blocks_per_slice = (slice_Wt + mm_N_full_block_wt - 1) / mm_N_full_block_wt;
#endif

    const uint32_t batch_size = input_tensor_B;
    const uint32_t last_mm_core_idx = mm_cores_y - 1;
    const uint32_t effective_worker_id = worker_id + (direction ? num_workers : 0);
    const uint32_t effective_advance_by_tiles = 2 * num_workers;

    CircularBuffer cb_in(input_cb);
    CircularBuffer cb_intermediate(intermediate_cb);
    CircularBuffer cb_out(output_cb);
#ifdef FUSE_RS_ADDCMUL
    CircularBuffer cb_addcmul_temp(addcmul_temp_cb);
    CircularBuffer cb_addcmul_a(addcmul_a_cb);
    CircularBuffer cb_addcmul_b(addcmul_b_cb);
#endif

    compute_kernel_hw_startup(input_cb, intermediate_cb, output_cb);
    add_init(input_cb, intermediate_cb, false);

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
#ifdef RS_SCATTER_ROWS
                    const auto row_cores =
                        get_row_slice_cores(actual_slice_idx, rows_per_slice, slice_Ht_per_core, mm_cores_y);
#else
                    const uint32_t mm_N_full_blocks_per_slice =
                        get_slice_N_block_info(actual_slice_idx, slice_Wt, mm_N_full_block_wt).first;
#endif
#ifdef FUSE_RS_ADDCMUL
                    const bool is_final_ring_step = (i == ring_size - 1);
#endif

                    for (uint32_t chunk_piece_idx = 0; chunk_piece_idx < mm_N_full_blocks_per_slice;
                         chunk_piece_idx++) {
                        uint32_t tile_row_in_mm_M_unit_block = 0;
                        uint32_t chunk_col_in_tiles = 0;
#ifdef RS_SCATTER_ROWS
                        uint32_t mm_core_idx = row_cores.first;
#else
                        uint32_t mm_core_idx = 0;
#endif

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
#ifdef RS_SCATTER_ROWS
                            row_cores.last,
#else
                            last_mm_core_idx,
#endif
                            effective_subchunk_size,
                            effective_chunk_width_in_tiles);

                        while (tiles_to_read > 0) {
                            const uint32_t tiles_to_read_in_this_step = std::min(tiles_to_read, tile_granularity);
                            tiles_to_read -= tiles_to_read_in_this_step;

#ifdef FUSE_RS_ADDCMUL
                            if (is_final_ring_step) {
                                // -------------------------------------------------------
                                // Fused addcmul at the final ring step:
                                //   output = a + scalar * (input + intermediate) * b
                                //
                                // Step 1: acc = input + intermediate -> addcmul_temp_cb
                                // -------------------------------------------------------
                                cb_in.wait_front(tile_granularity);
                                cb_intermediate.wait_front(tile_granularity);

                                add_init(input_cb, intermediate_cb, false);
                                reconfig_data_format(input_cb, intermediate_cb);

                                tile_regs_acquire();
                                for (uint32_t tile_id = 0; tile_id < tiles_to_read_in_this_step; tile_id++) {
                                    add_tiles(input_cb, intermediate_cb, tile_id, tile_id, tile_id);
                                }
                                tile_regs_commit();

                                cb_in.pop_front(tile_granularity);
                                cb_intermediate.pop_front(tile_granularity);

                                cb_addcmul_temp.reserve_back(tile_granularity);
                                tile_regs_wait();
                                pack_reconfig_data_format(addcmul_temp_cb);
                                for (uint32_t tile_id = 0; tile_id < tiles_to_read_in_this_step; tile_id++) {
                                    pack_tile(tile_id, addcmul_temp_cb);
                                }
                                tile_regs_release();
                                cb_addcmul_temp.push_back(tile_granularity);

                                // -------------------------------------------------------
                                // Step 2: scalar * acc * b -> pack back to addcmul_temp_cb
                                // When ADDCMUL_B_BROADCAST: b has 1 row per tile, broadcast across acc's rows.
                                // Otherwise: b has full rows (per-token), element-wise multiply.
                                // -------------------------------------------------------
                                cb_addcmul_temp.wait_front(tile_granularity);
                                cb_addcmul_b.wait_front(tile_granularity);

#ifdef ADDCMUL_B_BROADCAST
                                mul_bcast_rows_init(addcmul_temp_cb, addcmul_b_cb);
#else
                                mul_init(addcmul_temp_cb, addcmul_b_cb, 0, __builtin_LINE());
#endif
                                reconfig_data_format(addcmul_temp_cb, addcmul_b_cb);
                                pack_reconfig_data_format(addcmul_temp_cb);
                                binop_with_scalar_tile_init();

                                for (uint32_t tile_id = 0; tile_id < tiles_to_read_in_this_step; tile_id++) {
                                    tile_regs_acquire();
#ifdef ADDCMUL_B_BROADCAST
                                    mul_tiles_bcast<BroadcastType::ROW>(
                                        addcmul_temp_cb, addcmul_b_cb, tile_id, tile_id, 0);
#else
                                    mul_tiles(addcmul_temp_cb, addcmul_b_cb, tile_id, tile_id, 0);
#endif
                                    mul_unary_tile(0, fused_ternary_scalar_uint);
                                    tile_regs_commit();
                                    tile_regs_wait();
                                    pack_tile(0, addcmul_temp_cb);
                                    tile_regs_release();
                                }
                                cb_addcmul_b.pop_front(tile_granularity);
                                cb_addcmul_temp.pop_front(tile_granularity);
                                cb_addcmul_temp.reserve_back(tile_granularity);
                                cb_addcmul_temp.push_back(tile_granularity);

                                // -------------------------------------------------------
                                // Step 3: a + scalar*acc*b -> output_cb
                                // -------------------------------------------------------
                                cb_addcmul_temp.wait_front(tile_granularity);
                                cb_addcmul_a.wait_front(tile_granularity);

                                add_init(addcmul_temp_cb, addcmul_a_cb, false);
                                reconfig_data_format(addcmul_temp_cb, addcmul_a_cb);

                                tile_regs_acquire();
                                for (uint32_t tile_id = 0; tile_id < tiles_to_read_in_this_step; tile_id++) {
                                    add_tiles(addcmul_temp_cb, addcmul_a_cb, tile_id, tile_id, tile_id);
                                }
                                tile_regs_commit();

                                cb_addcmul_temp.pop_front(tile_granularity);
                                cb_addcmul_a.pop_front(tile_granularity);

                                cb_out.reserve_back(tile_granularity);
                                tile_regs_wait();
                                pack_reconfig_data_format(output_cb);
                                for (uint32_t tile_id = 0; tile_id < tiles_to_read_in_this_step; tile_id++) {
                                    pack_tile(tile_id, output_cb);
                                }
                                tile_regs_release();
                                cb_out.push_back(tile_granularity);
                            } else {
#endif
                                // Normal ring accumulation step: acc = input + intermediate
                                cb_in.wait_front(tile_granularity);
                                cb_intermediate.wait_front(tile_granularity);

                                tile_regs_acquire();
                                for (uint32_t tile_id = 0; tile_id < tiles_to_read_in_this_step; tile_id++) {
                                    add_tiles(input_cb, intermediate_cb, tile_id, tile_id, tile_id);
                                }
                                tile_regs_commit();

                                cb_in.pop_front(tile_granularity);
                                cb_intermediate.pop_front(tile_granularity);

                                cb_out.reserve_back(tile_granularity);
                                tile_regs_wait();
                                for (uint32_t tile_id = 0; tile_id < tiles_to_read_in_this_step; tile_id++) {
                                    pack_tile(tile_id, output_cb);
                                }
                                tile_regs_release();
                                cb_out.push_back(tile_granularity);
#ifdef FUSE_RS_ADDCMUL
                            }  // end else (non-final ring step)
#endif
                        }
                    }
                    slice_idx += direction ? -1 : 1;
                }
            }
        }
    }
}
