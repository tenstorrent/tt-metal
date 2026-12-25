// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <stdint.h>
#include <api/dataflow/dataflow_api.h>
#include "ttnn/operations/pool/device/kernels/pool_kernels_common.hpp"
#include "../grid_sample_reader_common.hpp"
#include "experimental/kernel_args.h"
#include "api/tensor/local_tensor_accessor.h"

#define PRINT_AND_PROFILE 0
#if PRINT_AND_PROFILE
#include "api/debug/kernel_profiler.hpp"
#include "api/debug/dprint.h"
#endif

// Push in_nblocks_c dummy input pages and one zeroed scalar page into their DFBs.
// Used for height-sharding padding sticks that have no real grid data:
// the compute kernel always consumes a fixed number of DFB entries per core,
// so we must push placeholder pages to keep reader and compute in sync.
// The scalar page is zeroed so the interpolation weight is 0, making the
// padded output harmless (written to the shard but masked by valid_sticks).
template <uint32_t scalar_dfb_id, uint32_t in_nblocks_c, typename InputDFB, typename ScalarDFB>
ALWI void push_noop_sticks(Noc noc, InputDFB input_dfb, ScalarDFB scalar_dfb) {
    for (uint32_t c_i = 0; c_i < in_nblocks_c; ++c_i) {
        input_dfb.reserve_back(1);
        input_dfb.push_back(1);
    }

    scalar_dfb.reserve_back(1);
    zero_out_page(noc, scalar_dfb);
    noc.async_read_barrier();
    scalar_dfb.push_back(1);
}

ALWI void advance_grid_index_bounded(
    uint32_t& in_grid_row_idx,
    uint32_t& grid_stick_idx,
    uint32_t& l1_grid_addr,
    uint32_t& grid_points_processed,
    uint32_t& curr_batch,
    const uint32_t grid_batching_factor,
    const uint32_t grid_stick_nbytes,
    const uint32_t grid_hw,
    const uint32_t grid_nsticks_per_core,
    const uint32_t input_batch) {
    ++in_grid_row_idx;
    if (in_grid_row_idx == grid_batching_factor) {
        in_grid_row_idx = 0;
        ++grid_stick_idx;
        l1_grid_addr += grid_stick_nbytes;
        ++grid_points_processed;
        if (grid_points_processed == grid_hw) {
            grid_points_processed = 0;
            if (curr_batch + 1 < input_batch) {
                ++curr_batch;
            }
        }
    }
}

void kernel_main() {
    // Runtime arguments
    const uint32_t global_grid_stick_start = get_arg(args::global_grid_stick_start);

    // Compile time arguments
    constexpr uint32_t input_stick_nbytes = get_arg(args::input_stick_nbytes);
    constexpr uint32_t grid_stick_nbytes = get_arg(args::grid_stick_nbytes);
    constexpr uint32_t input_batch = get_arg(args::input_batch);
    constexpr uint32_t input_height = get_arg(args::input_height);
    constexpr uint32_t input_width = get_arg(args::input_width);
    constexpr uint32_t grid_batching_factor = get_arg(args::grid_batching_factor);
    constexpr uint32_t grid_dtype = get_arg(args::grid_dtype);
    constexpr uint32_t grid_hw = get_arg(args::grid_hw);
    constexpr uint32_t use_precomputed_grid = get_arg(args::use_precomputed_grid);
    constexpr bool align_corners = get_arg(args::align_corners);
    constexpr uint32_t in_nblocks_c = get_arg(args::in_nblocks_c);
    constexpr uint32_t input_chunk_nbytes = get_arg(args::input_chunk_nbytes);
    constexpr bool last_chunk_partial = get_arg(args::last_chunk_partial);
    constexpr uint32_t split_reader = get_arg(args::split_reader);
    constexpr uint32_t reader_id = get_arg(args::reader_id);
    constexpr uint32_t grid_nsticks_per_core = get_arg(args::grid_nsticks_per_core);

    // Input tensor accessor for remote NOC reads
    const auto input_tensor_accessor = TensorAccessor(tensor::input);

    // Calculate starting batch from global grid stick position
    // All grid points in one grid stick are in the same batch
    const uint32_t starting_batch = global_grid_stick_start / grid_hw;

    // Zero out the input and scalar DFBs to handle invalid coordinates and unwritten weights properly
    Noc noc;
    DataflowBuffer input_dfb(dfb::in);
    DataflowBuffer scalar_dfb(dfb::scalar);
    zero_out_input_and_scalar_dfbs(noc, input_dfb, scalar_dfb);

    // This core's grid shard, read in place. It was written by the host or another core's NoC writes,
    // which bypass the DM cache on Quasar, so hold a lock over the whole shard: acquiring it invalidates
    // any lines a previous program left cached.
    const LocalTensorAccessor<uint16_t> grid_shard(tensor::grid);
    const auto grid_shard_lock =
        grid_shard.scoped_lock(0, grid_nsticks_per_core * grid_stick_nbytes / sizeof(uint16_t));
    const uint32_t l1_grid_base_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&grid_shard[0]));

    // Clamp this core's stick count to exclude height-sharding padding.
    // Padding sticks contain garbage that would produce invalid NOC addresses.
    constexpr uint32_t total_valid_sticks = input_batch * grid_hw;  // logical grid sticks across all batches
    const uint32_t remaining =  // valid sticks from this core's start to end of grid
        (global_grid_stick_start < total_valid_sticks) ? (total_valid_sticks - global_grid_stick_start) : 0;
    const uint32_t valid_sticks_this_core =  // min(assigned, remaining) — actual work for this core
        (remaining < grid_nsticks_per_core) ? remaining : grid_nsticks_per_core;

    // Process each grid stick assigned to this core
    uint32_t grid_stick_idx = 0;
    uint32_t l1_grid_addr = l1_grid_base_addr;

    // For split reader: track grid point index starting from reader_id
    uint32_t in_grid_row_idx = 0;

    // Track current batch and grid position for batch increment logic
    uint32_t curr_batch = starting_batch;
    uint32_t grid_points_processed = global_grid_stick_start % grid_hw;

    // Advance at start if needed
    if constexpr (split_reader && reader_id == 1) {
        advance_grid_index_bounded(
            in_grid_row_idx,
            grid_stick_idx,
            l1_grid_addr,
            grid_points_processed,
            curr_batch,
            grid_batching_factor,
            grid_stick_nbytes,
            grid_hw,
            grid_nsticks_per_core,
            input_batch);
    }

    while (grid_stick_idx < grid_nsticks_per_core) {
        if (grid_stick_idx < valid_sticks_this_core) {
            volatile tt_l1_ptr uint16_t* const grid_stick_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_grid_addr);

            uint32_t batch_offset = curr_batch * input_height * input_width;
            process_grid_point<
                grid_dtype,
                use_precomputed_grid,
                align_corners,
                input_height,
                input_width,
                input_stick_nbytes,
                in_nblocks_c,
                input_chunk_nbytes,
                last_chunk_partial,
                dfb::in,
                dfb::scalar>(
                noc, input_dfb, scalar_dfb, grid_stick_ptr, in_grid_row_idx, input_tensor_accessor, batch_offset);
        } else {
            // Padding stick from height-sharding — push zero-weight data to CBs
            // so the compute kernel receives the expected number of items.
            push_noop_sticks<dfb::scalar, in_nblocks_c>(noc, input_dfb, scalar_dfb);
        }

        // Always advance once after processing
        advance_grid_index_bounded(
            in_grid_row_idx,
            grid_stick_idx,
            l1_grid_addr,
            grid_points_processed,
            curr_batch,
            grid_batching_factor,
            grid_stick_nbytes,
            grid_hw,
            grid_nsticks_per_core,
            input_batch);

        // For split reader, advance one more time to skip the coordinate that the other reader will process
        if constexpr (split_reader) {
            advance_grid_index_bounded(
                in_grid_row_idx,
                grid_stick_idx,
                l1_grid_addr,
                grid_points_processed,
                curr_batch,
                grid_batching_factor,
                grid_stick_nbytes,
                grid_hw,
                grid_nsticks_per_core,
                input_batch);
        }
    }
}
