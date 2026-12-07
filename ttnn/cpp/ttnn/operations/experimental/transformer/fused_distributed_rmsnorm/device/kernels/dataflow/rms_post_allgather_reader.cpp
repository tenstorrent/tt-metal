// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * This kernel reads the layernorm inputs, per device statistics, and gamma, beta, epsilon from interleaved dram.
 */

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "api/debug/assert.h"
#include "api/tile_constants.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_tile_cols = get_arg(args::num_tile_cols);
    constexpr uint32_t block_size = get_arg(args::block_size);
    constexpr uint32_t stats_tiles_cols = get_arg(args::stats_tiles_cols);
    constexpr uint32_t reduce_factor = get_arg(args::reduce_factor);
    constexpr uint32_t epsilon_value = get_arg(args::epsilon_value);
    constexpr uint32_t head_dim_tiles = get_arg(args::head_dim_tiles);

    const uint32_t tile_row_start = get_arg(args::tile_row_start);
    const uint32_t tile_row_end = get_arg(args::tile_row_end);

    Noc noc;
    DataflowBuffer dfb_input(dfb::input);
    DataflowBuffer dfb_stats(dfb::stats);
    DataflowBuffer dfb_epsilon(dfb::epsilon);
#ifdef HAS_WEIGHT
    DataflowBuffer dfb_weight(dfb::weight);
#endif
#ifdef FUSE_ROPE
    DataflowBuffer dfb_transformation_mat(dfb::transformation_mat);
    DataflowBuffer dfb_rope_cos(dfb::rope_cos);
    DataflowBuffer dfb_rope_sin(dfb::rope_sin);
#endif

    // ublocks size defined in tiles
    const uint32_t input_tile_bytes = dfb_input.get_tile_size();
    const uint32_t stats_tile_bytes = dfb_stats.get_tile_size();
#ifdef HAS_WEIGHT
    const uint32_t weight_tile_bytes = dfb_weight.get_tile_size();
#endif
#ifdef FUSE_ROPE
    const uint32_t transformation_mat_tile_bytes = dfb_transformation_mat.get_tile_size();
    const uint32_t rope_cos_tile_bytes = dfb_rope_cos.get_tile_size();
    const uint32_t rope_sin_tile_bytes = dfb_rope_sin.get_tile_size();
#endif

    const auto input_accessor = TensorAccessor(tensor::input);
    const auto stats_accessor = TensorAccessor(tensor::stats);
#ifdef HAS_WEIGHT
    const auto weight_accessor = TensorAccessor(tensor::weight);
#endif
#ifdef FUSE_ROPE
    const auto transformation_mat_accessor = TensorAccessor(tensor::transformation_mat);
    const auto rope_cos_accessor = TensorAccessor(tensor::rope_cos);
    const auto rope_sin_accessor = TensorAccessor(tensor::rope_sin);
#endif

    /**
     * Op asserts that weight input is bf16.
     * We can calculate the bytes in a face-row and face for usage when reading the weight.
     */
    constexpr uint32_t bf16_datum_size_bytes = 2;
    constexpr uint32_t face_row_bytes = tt::constants::FACE_WIDTH * bf16_datum_size_bytes;
    constexpr uint32_t face_bytes = tt::constants::FACE_HW * bf16_datum_size_bytes;

    // Generate constant tiles for layernorm compute
    DataflowBuffer dfb_reduce_scalar(dfb::reduce_scalar);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        dfb::reduce_scalar,
        ckernel::PoolType::AVG,
        ckernel::ReduceDim::REDUCE_ROW,
        reduce_factor>(dfb_reduce_scalar);
    generate_bcast_col_scalar(dfb_epsilon, epsilon_value);

#ifdef FUSE_ROPE
    // Read the single-tile transformation matrix for ROPE.
    dfb_transformation_mat.reserve_back(1);
    noc.async_read(
        transformation_mat_accessor,
        dfb_transformation_mat,
        transformation_mat_tile_bytes,
        {.page_id = 0},
        {.offset_bytes = 0});
    noc.async_read_barrier();
    dfb_transformation_mat.push_back(1);
#endif

    for (uint32_t tile_row = tile_row_start; tile_row < tile_row_end; tile_row++) {
        uint32_t stats_tile_idx = tile_row * stats_tiles_cols;
        // Read stats tiles
        dfb_stats.reserve_back(stats_tiles_cols);
        uint32_t stats_wr_offset = 0;
        for (uint32_t col_tile = 0; col_tile < stats_tiles_cols; col_tile++) {
            noc.async_read(
                stats_accessor,
                dfb_stats,
                stats_tile_bytes,
                {.page_id = stats_tile_idx},
                {.offset_bytes = stats_wr_offset});
            stats_wr_offset += stats_tile_bytes;
            stats_tile_idx++;
        }
        noc.async_read_barrier();
        dfb_stats.push_back(stats_tiles_cols);

        // read input tiles
        uint32_t input_tile_idx = tile_row * num_tile_cols;
        for (uint32_t col_tile = 0; col_tile < num_tile_cols; col_tile += block_size) {
            dfb_input.reserve_back(block_size);
            uint32_t input_wr_offset = 0;

            for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                noc.async_read(
                    input_accessor,
                    dfb_input,
                    input_tile_bytes,
                    {.page_id = input_tile_idx},
                    {.offset_bytes = input_wr_offset});
                input_wr_offset += input_tile_bytes;
                input_tile_idx++;
            }
            noc.async_read_barrier();
            dfb_input.push_back(block_size);

#ifdef HAS_WEIGHT
            if (tile_row == tile_row_start) {
                dfb_weight.reserve_back(block_size);
                uint32_t weight_wr_offset = 0;
                for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                    // Rather than read a full tile containing sparse data,
                    // just read the first row of the tile from the faces.
                    noc.async_read(
                        weight_accessor,
                        dfb_weight,
                        face_row_bytes /*one face row*/,
                        {.page_id = col_tile + i, .offset_bytes = 0},
                        {.offset_bytes = weight_wr_offset});
                    noc.async_read(
                        weight_accessor,
                        dfb_weight,
                        face_row_bytes /*one face row*/,
                        {.page_id = col_tile + i, .offset_bytes = face_bytes},
                        {.offset_bytes = weight_wr_offset + face_bytes});
                    weight_wr_offset += weight_tile_bytes;
                }
                noc.async_read_barrier();
                dfb_weight.push_back(block_size);
            }
#endif
#ifdef FUSE_ROPE
            if (col_tile == 0) {
                /**
                 * When processing the first column of a specific row, read the sin/cos inputs for rope.
                 */
                uint32_t rope_tile_start_idx = tile_row * head_dim_tiles;
                dfb_rope_cos.reserve_back(head_dim_tiles);
                uint32_t rope_cos_wr_offset = 0;
                for (uint32_t i = 0; i < head_dim_tiles; i++) {
                    noc.async_read(
                        rope_cos_accessor,
                        dfb_rope_cos,
                        rope_cos_tile_bytes,
                        {.page_id = rope_tile_start_idx + i},
                        {.offset_bytes = rope_cos_wr_offset});
                    rope_cos_wr_offset += rope_cos_tile_bytes;
                }
                noc.async_read_barrier();
                dfb_rope_cos.push_back(head_dim_tiles);

                dfb_rope_sin.reserve_back(head_dim_tiles);
                uint32_t rope_sin_wr_offset = 0;
                for (uint32_t i = 0; i < head_dim_tiles; i++) {
                    noc.async_read(
                        rope_sin_accessor,
                        dfb_rope_sin,
                        rope_sin_tile_bytes,
                        {.page_id = rope_tile_start_idx + i},
                        {.offset_bytes = rope_sin_wr_offset});
                    rope_sin_wr_offset += rope_sin_tile_bytes;
                }
                noc.async_read_barrier();
                dfb_rope_sin.push_back(head_dim_tiles);
            }
#endif
        }
    }
}
