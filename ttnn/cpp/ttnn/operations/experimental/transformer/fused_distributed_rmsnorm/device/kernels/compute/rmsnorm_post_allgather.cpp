// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * This kernel computes rmsnorm, dependent on the RMSNORM define.
 * For rmsnorm we receive E(x**2) and compute the remaining normalization based on gamma, beta and epsilon.
 *   E(x**2) is contained in a one tile wide tensor containing E(x**2) in the left most column.
 */

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "experimental/kernel_args.h"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t num_tile_cols = get_arg(args::num_tile_cols);
    constexpr uint32_t block_size = get_arg(args::block_size);
    constexpr uint32_t stats_tiles_cols = get_arg(args::stats_tiles_cols);
    constexpr uint32_t head_dim_tiles = get_arg(args::head_dim_tiles);

    const uint32_t num_tile_rows_to_process = get_arg(args::num_tile_rows_to_process);

    DataflowBuffer dfb_stats(dfb::stats);
    DataflowBuffer dfb_reduce_scalar(dfb::reduce_scalar);
    DataflowBuffer dfb_epsilon(dfb::epsilon);
#ifdef FUSE_ROPE
    DataflowBuffer dfb_transformation_mat(dfb::transformation_mat);
#endif
    DataflowBuffer dfb_reduce_result(dfb::reduce_result);
#ifdef HAS_WEIGHT
    DataflowBuffer dfb_weight(dfb::weight);
#endif
#if defined(HAS_WEIGHT) || defined(FUSE_ROPE)
    DataflowBuffer dfb_intermediate(dfb::intermediate);
#endif
#ifdef FUSE_ROPE
    DataflowBuffer dfb_rotated_input(dfb::rotated_input);
    DataflowBuffer dfb_rope_cos(dfb::rope_cos);
    DataflowBuffer dfb_rope_sin(dfb::rope_sin);
#endif
    DataflowBuffer dfb_input(dfb::input);
    DataflowBuffer dfb_output(dfb::output);

#ifdef FUSE_ROPE
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::intermediate, dfb::transformation_mat, dfb::rotated_input);
    matmul_init(dfb::intermediate, dfb::transformation_mat);
#endif

    compute_kernel_hw_startup(dfb::input, dfb::input, dfb::input);

    dfb_reduce_scalar.wait_front(1);  // comes from the reader
    dfb_epsilon.wait_front(1);        // comes from the reader
#ifdef FUSE_ROPE
    dfb_transformation_mat.wait_front(1);
#endif

    /**
     * If there is a weight to apply (or if ROPE is fused), the result of x * RMS must be stored in an intermediate DFB.
     * Otherwise, the result can be written directly to the output DFB.
     * When applying the weight, the result of x * weight must be stored in an intermediate DFB if ROPE is fused,
     * otherwise it can be written directly to the output DFB.
     */
#if defined(FUSE_ROPE) || defined(HAS_WEIGHT)
    constexpr auto mul_rms_result_dfb = dfb::intermediate;
    auto& dfb_mul_rms_result = dfb_intermediate;
#else
    constexpr auto mul_rms_result_dfb = dfb::output;
    auto& dfb_mul_rms_result = dfb_output;
#endif
#ifdef FUSE_ROPE
    constexpr auto mul_weight_result_dfb = dfb::intermediate;
    auto& dfb_mul_weight_result = dfb_intermediate;
#else
    constexpr auto mul_weight_result_dfb = dfb::output;
    auto& dfb_mul_weight_result = dfb_output;
#endif

    for (uint32_t tile_row = 0; tile_row < num_tile_rows_to_process; tile_row++) {
        // ROPE tracking variables
        uint32_t rope_cos_tile_in_head = 0;
        uint32_t rope_sin_tile_in_head = 0;

        /*
         * Reduce stats input.
         * dfb::stats = [sum(x0**2), sum(x1**2), ...]
         * Uses auto-batched STREAMING mode - library handles DFB lifecycle
         */
        ckl::reduce<PoolType::AVG, ReduceDim::REDUCE_ROW, dfb::stats, dfb::reduce_scalar, dfb::reduce_result>(
            dfb_stats,
            dfb_reduce_scalar,
            dfb_reduce_result,
            ckl::ReduceInputBlockShape::row(stats_tiles_cols));

        // 1/sqrt(mean_squared + eps)
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::BinaryFpu<
                ckl::BinaryFpuOp::Add,
                ckl::input(dfb::reduce_result),
                ckl::input(dfb::epsilon, ckl::WaitPolicy::None, ckl::PopPolicy::None)>{dfb_reduce_result, dfb_epsilon},
            ckl::Rsqrt<ckl::Approx::Exact, ckl::Dst::D0>{},
            ckl::PackTile<ckl::output(dfb::reduce_result)>{dfb_reduce_result});

        /*
         * norm x
         * RMSNorm: X * 1/sqrt(E[X**2] + eps)
         */
        dfb_reduce_result.wait_front(1);
        for (uint32_t col_tile = 0; col_tile < num_tile_cols; col_tile += block_size) {
            ckl::mul<
                ckl::input(dfb::input, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                ckl::input(dfb::reduce_result, ckl::BroadcastDim::Col, ckl::WaitPolicy::None, ckl::PopPolicy::None),
                ckl::output(mul_rms_result_dfb, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>(
                ckl::IterationShape::tiles(block_size).block_size(block_size),
                dfb_input,
                dfb_reduce_result,
                dfb_mul_rms_result);

            /**
             * Weight (gamma) fusion
             */
#ifdef HAS_WEIGHT
            // cumulative wait
            dfb_weight.wait_front(col_tile + block_size);
            /**
             * The compute loop must be written like this because if rope is fused,
             * mul_weight_result_dfb == mul_rms_result_dfb
             * and so this is an in-place operation.
             * If rope is not fused, mul_weight_result_dfb == dfb::output
             */
            ckl::eltwise_chain(
                ckl::IterationShape::tiles(block_size).block_size(/*block_size=*/block_size),
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Mul,
                    ckl::input(
                        mul_rms_result_dfb,
                        ckl::WaitPolicy::PerBlockSize,
                        ckl::PopPolicy::PerBlockSize,
                        ckl::InputTileMapping::Block),
                    ckl::input(
                        dfb::weight,
                        ckl::BroadcastDim::Row,
                        ckl::WaitPolicy::None,
                        ckl::PopPolicy::None,
                        ckl::InputTileMapping::Block,
                        ckl::DataFormatReconfig::Enabled,
                        ckl::TileAddressing::Offset)>{dfb_mul_rms_result, dfb_weight, 0u, col_tile},
                ckl::PackTile<ckl::output(
                    mul_weight_result_dfb, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{
                    dfb_mul_weight_result});
#endif

            /**
             * ROPE fusion
             */
#ifdef FUSE_ROPE
            /**
             * Rotate the input, write to dfb::rotated_input
             */
            reconfig_data_format(dfb::transformation_mat, dfb::intermediate);
            pack_reconfig_data_format(dfb::rotated_input);
            matmul_init(dfb::intermediate, dfb::transformation_mat);
            dfb_intermediate.wait_front(block_size);
            dfb_rotated_input.reserve_back(block_size);
            tile_regs_acquire();
            tile_regs_wait();

            for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                matmul_tiles(dfb::intermediate, dfb::transformation_mat, i, 0, i);
                pack_tile(i, dfb::rotated_input);
            }

            tile_regs_commit();
            tile_regs_release();
            dfb_rotated_input.push_back(block_size);

            /**
             * Write x * cos in-place to mul_rms_result_dfb (dfb::intermediate)
             */
            reconfig_data_format(dfb::intermediate, dfb::rope_cos);
            pack_reconfig_data_format(dfb::intermediate);
            mul_init(dfb::intermediate, dfb::rope_cos);
            dfb_rope_cos.wait_front(head_dim_tiles);

            tile_regs_acquire();
            for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                mul_tiles(dfb::intermediate, dfb::rope_cos, i, rope_cos_tile_in_head, i);
                rope_cos_tile_in_head++;
                if (rope_cos_tile_in_head == head_dim_tiles) {
                    // Stride heads, reset the index
                    rope_cos_tile_in_head = 0;
                }
            }
            tile_regs_commit();
            // Write in-place to dfb::intermediate
            dfb_intermediate.pop_front(block_size);
            dfb_intermediate.reserve_back(block_size);
            tile_regs_wait();
            for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                pack_tile(i, dfb::intermediate);
            }
            tile_regs_release();
            dfb_intermediate.push_back(block_size);

            /**
             * Write x_rotated * sin in-place to dfb::rotated_input
             */
            reconfig_data_format(dfb::rotated_input, dfb::rope_sin);
            pack_reconfig_data_format(dfb::rotated_input);
            mul_init(dfb::rotated_input, dfb::rope_sin);
            dfb_rope_sin.wait_front(head_dim_tiles);
            dfb_rotated_input.wait_front(block_size);

            tile_regs_acquire();
            for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                mul_tiles(dfb::rotated_input, dfb::rope_sin, i, rope_sin_tile_in_head, i);
                rope_sin_tile_in_head++;
                if (rope_sin_tile_in_head == head_dim_tiles) {
                    // Stride heads, reset the index
                    rope_sin_tile_in_head = 0;
                }
            }
            tile_regs_commit();
            // Write in-place to dfb::rotated_input
            dfb_rotated_input.pop_front(block_size);
            dfb_rotated_input.reserve_back(block_size);
            tile_regs_wait();
            for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                pack_tile(i, dfb::rotated_input);
            }
            tile_regs_release();
            dfb_rotated_input.push_back(block_size);

            /**
             * Write cos_interim + sin_interim to dfb::output
             */
            ckl::add<
                ckl::input(
                    dfb::intermediate, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                ckl::input(
                    dfb::rotated_input, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                ckl::output(dfb::output, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>(
                ckl::IterationShape::tiles(block_size).block_size(block_size),
                dfb_intermediate,
                dfb_rotated_input,
                dfb_output);

            // Reconfigure for mul_bcast_col
            reconfig_data_format(dfb::input, dfb::reduce_result);
            pack_reconfig_data_format(mul_rms_result_dfb);
            mul_bcast_cols_init(dfb::input, dfb::reduce_result);
#endif
        }
        dfb_reduce_result.pop_front(1);

#ifdef FUSE_ROPE
        // We have processed an entire row, so free up the rope cos/sin DFBs
        dfb_rope_cos.pop_front(head_dim_tiles);
        dfb_rope_sin.pop_front(head_dim_tiles);
#endif
    }
    dfb_epsilon.pop_front(1);
    dfb_reduce_scalar.pop_front(1);
#ifdef HAS_WEIGHT
    dfb_weight.pop_front(num_tile_cols);
#endif
#ifdef FUSE_ROPE
    dfb_transformation_mat.pop_front(1);
#endif
}
