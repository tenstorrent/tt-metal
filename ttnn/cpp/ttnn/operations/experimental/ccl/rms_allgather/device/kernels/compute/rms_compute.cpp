// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include <optional>
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/layernorm.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"

namespace ckl = compute_kernel_lib;

// SPLIT REDUCE across Cores
void kernel_main() {
    constexpr uint32_t num_blocks_first_stage = get_arg(args::num_blocks_first_stage);
    constexpr uint32_t block_w = get_arg(args::block_w);
    constexpr uint32_t subblock_w_const = get_arg(args::subblock_w);
    constexpr uint32_t num_subblocks_w = get_arg(args::num_subblocks_w);
    constexpr bool is_allgather_worker = get_arg(args::is_allgather_worker) == 1;
    constexpr uint32_t num_tiles_per_block = get_arg(args::num_tiles_per_block);
    constexpr bool FLOAT32_DTYPE = get_arg(args::float32_dtype) == 1;
    constexpr uint32_t num_blocks_second_stage = get_arg(args::num_blocks_second_stage);

    // Circular Buffers Pre
    constexpr uint32_t cb_scaler = dfb::scaler;
    constexpr uint32_t cb_scaler_global = dfb::scaler_global;
    constexpr uint32_t cb_ex_partial2 = dfb::ex_partial2;
    constexpr uint32_t cb_ex2 = dfb::ex2;
    constexpr uint32_t cb_ex_external2 = dfb::ex_external2;
    constexpr uint32_t cb_to_allgather_writer = dfb::to_allgather;  // output
    constexpr uint32_t cb_x = dfb::x2;
    constexpr uint32_t cb_in0 = dfb::pre_in0;  // Input, or residual with FUSE_PRE_ADD
#ifdef FUSE_PRE_ADD
    constexpr uint32_t fuse_preadd_cb_in = dfb::updated_residual;  // residual, overwritten with the sum
    constexpr uint32_t cb_in1 = dfb::original_input;
#endif

    // Circular Buffers Post
    constexpr uint32_t cb_out = dfb::out;  // non reshard output or CB to resharder
#ifdef ALL_GATHER_CORE
    constexpr uint32_t cb_stats = dfb::stats;  // Input Stats Tensor
    constexpr uint32_t cb_var = dfb::var;
    constexpr uint32_t cb_stats_reduced = dfb::stats_reduced;
    constexpr uint32_t cb_eps = dfb::eps;
#endif
    constexpr uint32_t cb_xmm = dfb::in0;  // Input Tensor
    constexpr uint32_t post_cb_scaler_global = dfb::post_scaler_global;
    constexpr uint32_t cb_im = dfb::im;
    constexpr uint32_t cb_gamma = dfb::gamma;
    constexpr uint32_t cb_ex_global = dfb::ex_global;
    constexpr uint32_t signaling_cb = dfb::signaling;

    constexpr uint32_t num_blocks_second_stage_reduction = num_blocks_first_stage + num_blocks_second_stage - 1;

    volatile uint32_t subblock_w_volatile = subblock_w_const;

    const uint32_t num_reduce_tiles_per_block_h =
        get_arg(args::num_reduce_tiles_per_block_h);  // This value is the same for all cores, except ones that have
                                                      // padding tiles in it. In that case, skip reduce for padding
                                                      // tiles.

    constexpr uint32_t dst0 = 0;
    constexpr uint32_t scaler0 = 0;
#ifdef FUSE_PRE_ADD
    constexpr uint32_t cb_in = fuse_preadd_cb_in;
#else
    constexpr uint32_t cb_in = cb_in0;
#endif

    constexpr uint32_t cb_x2 = cb_x;  // x^2

#ifdef FUSE_PRE_ADD
    DataflowBuffer cb_in0_obj(cb_in0);
    DataflowBuffer cb_in1_obj(cb_in1);
#endif
    DataflowBuffer cb_in_obj(cb_in);
    DataflowBuffer cb_x2_obj(cb_x2);
    DataflowBuffer cb_scaler_obj(cb_scaler);
    DataflowBuffer cb_ex_partial2_obj(cb_ex_partial2);
    DataflowBuffer cb_signaling(signaling_cb);
    std::optional<DataflowBufferAnyPattern> cb_ex_external2_obj;
    std::optional<DataflowBufferAnyPattern> cb_scaler_global_obj;
    std::optional<DataflowBufferAnyPattern> cb_to_allgather_writer_obj;
    std::optional<DataflowBufferAnyPattern> cb_ex2_obj;
    std::optional<DataflowBufferAnyPattern> post_cb_scaler_global_obj;
    std::optional<DataflowBufferAnyPattern> cb_eps_obj;
#ifdef ALL_GATHER_CORE
    DataflowBuffer cb_stats_dfb(cb_stats);
    DataflowBuffer cb_var_obj(cb_var);
    DataflowBuffer cb_stats_reduced_obj(cb_stats_reduced);
#endif
    if constexpr (is_allgather_worker) {
        cb_ex_external2_obj.emplace(cb_ex_external2);
        cb_scaler_global_obj.emplace(cb_scaler_global);
        post_cb_scaler_global_obj.emplace(post_cb_scaler_global);
    }

    const uint32_t subblock_w = (block_w <= 2) ? subblock_w_volatile : subblock_w_const;

    int index_subblock_w_offset = 0;
    int index_h_offset = 0;
    int index = 0;

// pre-add x + y
#ifdef FUSE_PRE_ADD
    compute_kernel_hw_startup(cb_in0, cb_in1, cb_in);
    ckl::add<
        ckl::input(cb_in0, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::InputTileMapping::Block),
        ckl::input(cb_in1, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::InputTileMapping::Block),
        ckl::output(cb_in, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>(
        ckl::IterationShape::tiles(num_tiles_per_block).block_size(subblock_w), cb_in0_obj, cb_in1_obj, cb_in_obj);
    index_h_offset += block_w;
    cb_in_obj.wait_front(num_tiles_per_block);
    pack_reconfig_data_format(cb_in, cb_x2);
    reconfig_data_format(cb_in0, cb_in, cb_in1, cb_in);
#else
    // TODO(#52395): compute_kernel_hw_startup is a call-once API; this mid-kernel re-init (preserving the pre-cleanup
    // full-init behaviour) should become a targeted DST re-arm.
    compute_kernel_hw_startup(cb_in, cb_in, cb_x2);
#endif

    ckl::square<
        ckl::input(cb_in, ckl::WaitPolicy::None, ckl::PopPolicy::None, ckl::InputTileMapping::Block),
        ckl::output(cb_x2, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd, ckl::DataFormatReconfig::Disabled)>(
        ckl::IterationShape::tiles(num_tiles_per_block).block_size(subblock_w), cb_in_obj, cb_x2_obj);

    // E(x^2)
    reconfig_data_format(cb_scaler, cb_x2);

    cb_x2_obj.wait_front(num_tiles_per_block);
    cb_scaler_obj.wait_front(1);

    cb_ex_partial2_obj.reserve_back(1);  // RMS E(x2) #Layernorm //E(x) and E(x^2)

    reduce_init<PoolType::AVG, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler, cb_ex_partial2);
    index_h_offset = 0;
    tile_regs_acquire();
    for (uint32_t w = 0; w < num_reduce_tiles_per_block_h; w++) {
        // TODO(#38448): Temporary workaround pending further debug; do not copy this pattern elsewhere.
        tensix_sync();
        reduce_tile<PoolType::AVG, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler, w + index_h_offset, scaler0, dst0);
    }

    tile_regs_commit();
    tile_regs_wait();
    pack_tile(dst0, cb_ex_partial2);
    tile_regs_release();
    index_h_offset += block_w;
    reduce_uninit();
    cb_x2_obj.pop_front(num_tiles_per_block);
    cb_scaler_obj.pop_front(1);
    cb_ex_partial2_obj.push_back(1);

    // global reduce, cb_ex <-- cb_ex_external2, cb_ex_partial2
    if constexpr (is_allgather_worker) {
        const uint32_t num_tiles_per_allgather_worker = get_arg(args::num_tiles_per_allgather_worker);
        const bool use_two_stage_reduce = get_arg(args::use_two_stage_reduce) == 1;
        const bool is_second_stage_reader = get_arg(args::is_second_stage_reader) == 1;
        uint32_t num_blocks_reduce;
        num_blocks_reduce = (is_second_stage_reader) ? num_blocks_second_stage_reduction : num_blocks_first_stage;
        const auto reduce_block = ckl::ReduceInputBlockShape::of(num_tiles_per_allgather_worker, num_blocks_reduce);

        if (!use_two_stage_reduce || is_second_stage_reader) {
            cb_to_allgather_writer_obj.emplace(cb_to_allgather_writer);
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_ex_external2,
                cb_scaler_global,
                cb_to_allgather_writer,
                ckl::ReduceInputPolicy::WaitAndPopPerTile,
                ckl::ReduceDataFormatReconfigMode::INPUT>(
                *cb_ex_external2_obj, *cb_scaler_global_obj, *cb_to_allgather_writer_obj, reduce_block);
        } else {
            cb_ex2_obj.emplace(cb_ex2);
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_ex_external2,
                cb_scaler_global,
                cb_ex2,
                ckl::ReduceInputPolicy::WaitAndPopPerTile,
                ckl::ReduceDataFormatReconfigMode::INPUT>(
                *cb_ex_external2_obj, *cb_scaler_global_obj, *cb_ex2_obj, reduce_block);
        }
        cb_scaler_global_obj->pop_front(1);
    }

    // Waits for stats tensor to have valid data
    cb_signaling.wait_front(1);
    cb_signaling.pop_front(1);
    constexpr uint32_t post_dst0 = 0;
    constexpr uint32_t post_scaler0 = 0;
    // TODO(#52395): compute_kernel_hw_startup is a call-once API; this mid-kernel re-init (preserving the pre-cleanup
    // full-init behaviour) should become a targeted DST re-arm.
#ifdef ALL_GATHER_CORE
    compute_kernel_hw_startup(cb_stats, post_cb_scaler_global, cb_var);
#else
    // cb_im has the format of the statistics buffers, which exist only on the sender core.
    compute_kernel_hw_startup(cb_im, post_cb_scaler_global, cb_im);
#endif
    index_subblock_w_offset = 0;
    index_h_offset = 0;
    index = 0;

    constexpr uint32_t cb_outgamma = cb_out;
    DataflowBuffer cb_xmm_obj(cb_xmm);
    DataflowBuffer cb_ex_global_obj(cb_ex_global);
    DataflowBuffer cb_im_obj(cb_im);
    DataflowBuffer cb_gamma_obj(cb_gamma);
    DataflowBuffer cb_outgamma_obj(cb_outgamma);
    if constexpr (is_allgather_worker) {
#ifdef ALL_GATHER_CORE
        {
            uint32_t num_distributed_blocks = get_arg(args::num_distributed_blocks);
            cb_eps_obj.emplace(cb_eps);

            // The factory gives cb_var and cb_x2 the same cb_data_format, so the existing packer
            // configuration also covers this INPUT-only reduce after the stats handshake.
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_stats,
                post_cb_scaler_global,
                cb_var,
                ckl::ReduceInputPolicy::NoWaitNoPop,
                ckl::ReduceDataFormatReconfigMode::INPUT>(
                cb_stats_dfb,
                *post_cb_scaler_global_obj,
                cb_var_obj,
                ckl::ReduceInputBlockShape::row(num_distributed_blocks));
            cb_stats_dfb.pop_front(num_distributed_blocks);

            // Reduce distributed E[x^2], then compute 1/sqrt(E[x^2] + eps).
            // cb_var is cb_stats in case of RMS norm
            ckl::eltwise_chain(
                ckl::IterationShape::one_tile(),
                ckl::BinaryFpu<ckl::BinaryFpuOp::Add, ckl::input(cb_var), ckl::input(cb_eps)>{cb_var_obj, *cb_eps_obj},
                ckl::Rsqrt<ckl::Approx::Exact, ckl::Dst::D0>{},
                ckl::PackTile<ckl::output(cb_stats_reduced)>{cb_stats_reduced_obj});
        }
#else
        post_cb_scaler_global_obj->wait_front(1);
#endif
        post_cb_scaler_global_obj->pop_front(1);
    }
    // Normalize x with the gathered reciprocal RMS, then apply gamma.
    ckl::mul<
        ckl::input(cb_xmm, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
        ckl::input(cb_ex_global, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd),
        ckl::output(cb_im, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>(
        ckl::IterationShape::tiles(num_tiles_per_block).block_size(subblock_w),
        cb_xmm_obj,
        cb_ex_global_obj,
        cb_im_obj);

    ckl::mul<
        ckl::input(cb_im, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
        ckl::input(
            cb_gamma,
            ckl::BroadcastDim::Row,
            ckl::WaitPolicy::Upfront,
            ckl::PopPolicy::AtEnd,
            ckl::InputTileMapping::Block),
        ckl::output(cb_outgamma, ckl::ReservePolicy::Upfront, ckl::PushPolicy::PerBlockSize)>(
        ckl::IterationShape::tiles(num_tiles_per_block).block_size(subblock_w),
        cb_im_obj,
        cb_gamma_obj,
        cb_outgamma_obj);
#ifdef SKIP_WRITE_BACK
    // No reshard writer: this kernel is the output DFB's only consumer. The DFB is the output shard, so popping
    // keeps the data.
    cb_outgamma_obj.wait_front(num_tiles_per_block);
    cb_outgamma_obj.pop_front(num_tiles_per_block);
#endif
}
