// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <stdint.h>
#include <api/dataflow/dataflow_api.h>
#include "api/debug/dprint.h"
#include <ttnn/cpp/ttnn/operations/pool/device/kernels/pool_kernels_common.hpp>
#include "../grid_sample_reader_common.hpp"
// experimental headers already included via grid_sample_reader_common.hpp
#include "experimental/kernel_args.h"
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"

// GRID_INTERLEAVED is defined when the grid tensor is interleaved (read here page by page through
// tensor::grid into the private scratch::grid_stick); it is absent when the grid is sharded (read in place
// from the local grid shard).
//
// No DFBs: on Quasar a data-movement kernel cannot bind a DFB as both producer and consumer, and these
// writers are the only kernels. The output shard is written in place through tensor::output, and the
// zeroed fill stick lives in the private scratch::fill.

// Process single grid point for nearest neighbor - adapted from common utilities
template <
    uint32_t grid_dtype,
    bool is_sharded,
    bool use_precomputed_grid,
    bool align_corners,
    uint32_t input_height,
    uint32_t input_width,
    uint32_t input_stick_nbytes,
    typename TensorAccessor,
    typename GridPtrType,
    typename Output,
    typename FillSrc>
ALWI void process_grid_point_nearest(
    Noc noc,
    GridPtrType grid_ptr,
    uint32_t grid_idx,
    const TensorAccessor& input_tensor_accessor,
    uint32_t batch_offset,
    const Output& output,
    uint32_t output_write_offset,
    const FillSrc& fill) {
    // Compute scaling factors to match prepare_grid.cpp
    constexpr float input_height_f = float(input_height);
    constexpr float input_width_f = float(input_width);

    // Scale factors for coordinate transformation based on align_corners mode
    constexpr float height_scale =
        align_corners ? ((input_height > 1) ? (input_height_f - 1.0f) * 0.5f : 0.0f) : input_height_f * 0.5f;
    constexpr float width_scale =
        align_corners ? ((input_width > 1) ? (input_width_f - 1.0f) * 0.5f : 0.0f) : input_width_f * 0.5f;
    constexpr float height_offset = align_corners ? 0.0f : -0.5f;
    constexpr float width_offset = align_corners ? 0.0f : -0.5f;

    int32_t nearest_h, nearest_w;

    if constexpr (use_precomputed_grid) {
        // Each precomputed grid entry for nearest mode has 2 values (coordinates only)
        const uint32_t precomputed_data_offset = grid_idx * PRECOMPUTED_GRID_ELEMENTS_PER_POINT_NEAREST;
        const int16_t h_raw = *reinterpret_cast<volatile int16_t*>(&grid_ptr[precomputed_data_offset + 0]);
        const int16_t w_raw = *reinterpret_cast<volatile int16_t*>(&grid_ptr[precomputed_data_offset + 1]);

        nearest_h = static_cast<int32_t>(h_raw);
        nearest_w = static_cast<int32_t>(w_raw);
    } else {
        // Each regular grid entry has 2 values: x, y coordinates - compute nearest neighbor
        float h_coord_rel, w_coord_rel;
        if constexpr (grid_dtype == DTYPE_FLOAT32) {
            // For FLOAT32 grid, each coordinate is a 32-bit float
            volatile tt_l1_ptr float* float_data = reinterpret_cast<volatile tt_l1_ptr float*>(grid_ptr);
            const uint32_t float_offset = grid_idx * STANDARD_GRID_ELEMENTS_PER_POINT;
            w_coord_rel = float_data[float_offset + 0];  // x coordinate
            h_coord_rel = float_data[float_offset + 1];  // y coordinate
        } else {
            // For BFLOAT16 grid, read as uint16 and convert
            const uint32_t coordinate_pair_offset = grid_idx * STANDARD_GRID_ELEMENTS_PER_POINT;
            const uint16_t h_coord_raw = grid_ptr[coordinate_pair_offset + 1];  // y coordinate
            const uint16_t w_coord_raw = grid_ptr[coordinate_pair_offset + 0];  // x coordinate
            h_coord_rel = bf16_to_fp32(h_coord_raw);
            w_coord_rel = bf16_to_fp32(w_coord_raw);
        }

        // Transform to image coordinates using the same formula as prepare_grid.cpp
        const float h_coord_image = ((h_coord_rel + 1.0f) * height_scale) + height_offset;
        const float w_coord_image = ((w_coord_rel + 1.0f) * width_scale) + width_offset;
        if constexpr (align_corners) {
            // For align_corners=True, use floor(coord) directly
            nearest_h = static_cast<int32_t>(round(h_coord_image));
            nearest_w = static_cast<int32_t>(round(w_coord_image));
        } else {
            // For nearest neighbor, use floor(coord + 0.5) to match preprocessing
            nearest_h = static_cast<int32_t>(floor(h_coord_image + 0.5f));
            nearest_w = static_cast<int32_t>(floor(w_coord_image + 0.5f));
        }
    }

    // Full coordinate validation for both precomputed and regular grids.
    // This catches out-of-bounds coordinates from padded shard data in addition
    // to the precomputed grid sentinel value (-1), which fails the >= 0 check.
    bool h_valid = is_coordinate_valid(nearest_h, input_height);
    bool w_valid = is_coordinate_valid(nearest_w, input_width);

    if (h_valid && w_valid) {
        // Read the nearest neighbor pixel
        const uint32_t input_stick_index = batch_offset + (nearest_h * input_width) + nearest_w;
        noc.async_read(
            input_tensor_accessor,
            output,
            input_stick_nbytes,
            {.page_id = input_stick_index},
            {.offset_bytes = output_write_offset});
    } else {
        noc.async_read(fill, output, input_stick_nbytes, {}, {.offset_bytes = output_write_offset});
    }
}

// Advance grid index utility - same as sharded reader
template <bool is_sharded>
ALWI void advance_grid_index(
    uint32_t& in_grid_row_idx,
    uint32_t& grid_stick_idx,
    uint32_t& l1_grid_addr,
    uint32_t& grid_points_processed,
    uint32_t& curr_batch,
    const uint32_t grid_batching_factor,
    const uint32_t grid_stick_nbytes,
    const uint32_t grid_hw,
    const uint32_t grid_nsticks_per_core) {
    ++in_grid_row_idx;
    if (in_grid_row_idx == grid_batching_factor) {
        in_grid_row_idx = 0;
        ++grid_stick_idx;
        if constexpr (is_sharded) {
            l1_grid_addr += grid_stick_nbytes;
        }
        ++grid_points_processed;
        if (grid_points_processed == grid_hw) {
            grid_points_processed = 0;
            ++curr_batch;
        }
    }
}

void kernel_main() {
    // Compile time arguments - same as sharded reader
    // dfb::out is the output (instead of the bilinear reader's scalar buffer)
    constexpr uint32_t input_stick_nbytes = get_arg(args::input_stick_nbytes);
    constexpr uint32_t grid_stick_nbytes = get_arg(args::grid_stick_nbytes);
    constexpr uint32_t input_height = get_arg(args::input_height);
    constexpr uint32_t input_width = get_arg(args::input_width);
    constexpr uint32_t grid_batching_factor = get_arg(args::grid_batching_factor);
    constexpr uint32_t grid_dtype = get_arg(args::grid_dtype);
    constexpr uint32_t grid_hw = get_arg(args::grid_hw);
    constexpr uint32_t use_precomputed_grid = get_arg(args::use_precomputed_grid);
    constexpr uint32_t align_corners = get_arg(args::align_corners);
    constexpr uint32_t split_reader = get_arg(args::split_reader);
    constexpr uint32_t reader_id = get_arg(args::reader_id);
    constexpr uint32_t grid_nsticks_per_core = get_arg(args::grid_nsticks_per_core);
    constexpr uint32_t is_sharded = get_arg(args::is_sharded);
    constexpr uint32_t batch_size = get_arg(args::batch_size);

    uint32_t global_grid_stick_start = 0;
    uint32_t start_page_id = 0;
#ifndef GRID_INTERLEAVED
    // Runtime arguments - same as sharded reader
    global_grid_stick_start = get_arg(args::global_grid_stick_start);
#else
    start_page_id = get_arg(args::start_page_id);
    global_grid_stick_start = start_page_id;
#endif

    // Input tensor accessor for remote NOC reads - same as sharded reader
    const auto input_tensor_accessor = TensorAccessor(tensor::input);

#ifdef GRID_INTERLEAVED
    const auto grid_tensor_accessor = TensorAccessor(tensor::grid);
#endif

    // Calculate starting batch from global grid stick position
    const uint32_t starting_batch = global_grid_stick_start / grid_hw;

    Noc noc;
    const LocalTensorAccessor<uint32_t> output(tensor::output);

#ifdef GRID_INTERLEAVED
    // Landing area for one grid stick at a time.
    const Scratchpad<uint16_t> grid_stick(scratch::grid_stick);
    const uint32_t l1_grid_base_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&grid_stick[0]));
#else
    // This core's grid shard, read in place. The host or another core wrote it over the NoC, which bypasses
    // the DM cache on Quasar, so hold a lock over the whole shard: acquiring it invalidates stale lines.
    const LocalTensorAccessor<uint16_t> grid_shard(tensor::grid);
    const auto grid_shard_lock =
        grid_shard.scoped_lock(0, grid_nsticks_per_core * grid_stick_nbytes / sizeof(uint16_t));
    const uint32_t l1_grid_base_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&grid_shard[0]));
#endif

    // Process each grid stick assigned to this core
    uint32_t grid_stick_idx = 0;
    uint32_t l1_grid_addr = l1_grid_base_addr;

    // Zeroed stick copied in for out-of-range samples. The stores go through the DM cache on Quasar; releasing
    // the lock writes them back before the NoC reads the stick.
    const Scratchpad<uint32_t> fill(scratch::fill);
    {
        const auto fill_lock = fill.scoped_lock(0, input_stick_nbytes / sizeof(uint32_t));
        for (uint32_t i = 0; i < input_stick_nbytes / sizeof(uint32_t); i++) {
            fill[i] = 0;
        }
    }

    // For split reader: track grid point index starting from reader_id
    uint32_t in_grid_row_idx = 0;

    // Track current batch and grid position for batch increment logic
    uint32_t curr_batch = starting_batch;
    uint32_t grid_points_processed = global_grid_stick_start % grid_hw;
    // Advance at start if needed (for split reader)
    if constexpr (split_reader && reader_id == 1) {
        advance_grid_index<is_sharded>(
            in_grid_row_idx,
            grid_stick_idx,
            l1_grid_addr,
            grid_points_processed,
            curr_batch,
            grid_batching_factor,
            grid_stick_nbytes,
            grid_hw,
            grid_nsticks_per_core);
    }

    while (grid_stick_idx < grid_nsticks_per_core) {
        volatile tt_l1_ptr uint16_t* grid_stick_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_grid_addr);

        uint32_t batch_offset = curr_batch * input_height * input_width;

#ifdef GRID_INTERLEAVED
        noc.async_read(
            grid_tensor_accessor, grid_stick, grid_stick_nbytes, {.page_id = grid_stick_idx + start_page_id}, {});
        noc.async_read_barrier();
        // The NoC wrote the stick behind the DM cache: invalidate it before reading it.
        const auto grid_stick_lock = grid_stick.scoped_lock(0, grid_stick_nbytes / sizeof(uint16_t));
#endif
        uint32_t output_write_offset =
            grid_stick_idx * grid_batching_factor * input_stick_nbytes + in_grid_row_idx * input_stick_nbytes;

        if (curr_batch < batch_size) {
            // Process nearest neighbor sampling and write directly to output
            process_grid_point_nearest<
                grid_dtype,
                is_sharded,
                use_precomputed_grid,
                align_corners,
                input_height,
                input_width,
                input_stick_nbytes>(
                noc,
                grid_stick_ptr,
                in_grid_row_idx,
                input_tensor_accessor,
                batch_offset,
                output,
                output_write_offset,
                fill);
        } else {
            // Padding stick beyond valid batches - write zeros
            noc.async_read(fill, output, input_stick_nbytes, {}, {.offset_bytes = output_write_offset});
        }

        // Always advance once after processing
        advance_grid_index<is_sharded>(
            in_grid_row_idx,
            grid_stick_idx,
            l1_grid_addr,
            grid_points_processed,
            curr_batch,
            grid_batching_factor,
            grid_stick_nbytes,
            grid_hw,
            grid_nsticks_per_core);

        // For split reader, advance one more time to skip the coordinate that the other reader will process
        if constexpr (split_reader) {
            advance_grid_index<is_sharded>(
                in_grid_row_idx,
                grid_stick_idx,
                l1_grid_addr,
                grid_points_processed,
                curr_batch,
                grid_batching_factor,
                grid_stick_nbytes,
                grid_hw,
                grid_nsticks_per_core);
        }
    }
    noc.async_read_barrier();
}
