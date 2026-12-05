// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute for routed_expert_rms_norm: this core's tile-rows of each local expert, normalized the
// way ttnn.rms_norm does with a gamma. A tile-row stays resident in cb_x for two passes:
//   1. mean of squares: each block is squared into cb_x2 and reduced into a running row sum that
//      is spilled to cb_accumulate between blocks and scaled by 1/W after the last
//      (layernorm_large_tensor.cpp's variance loop, RMSNorm branch);
//   2. x * rsqrt(mean + eps) * gamma, block by block (layernorm.cpp's RMSNorm path with gamma).
// UNPACK derives this core's tile-row count for each expert from the counts and offsets the reader published
// and hands it to MATH and PACK through the mailbox, as fused_swiglu.cpp does.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tile_constants.h"
#include "ttnn/operations/normalization/kernel_util/generic/bit.h"
#include "ttnn/operations/normalization/kernel_util/generic/blocked_range.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"  // Rsqrt
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"  // Square
#include "ttnn/operations/experimental/deepseek_prefill/routed_expert_rms_norm/device/kernels/routed_expert_rms_norm_split.hpp"

namespace ckl = compute_kernel_lib;
namespace generic = norm::kernel_util::generic;

void kernel_main() {
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_gamma = get_named_compile_time_arg_val("cb_gamma");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_eps = get_named_compile_time_arg_val("cb_eps");
    constexpr uint32_t cb_x2 = get_named_compile_time_arg_val("cb_x2");
    constexpr uint32_t cb_accumulate = get_named_compile_time_arg_val("cb_accumulate");
    constexpr uint32_t cb_ex2 = get_named_compile_time_arg_val("cb_ex2");
    constexpr uint32_t cb_ex2pe = get_named_compile_time_arg_val("cb_ex2pe");
    constexpr uint32_t cb_fusion = get_named_compile_time_arg_val("cb_fusion");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_counts = get_named_compile_time_arg_val("cb_counts");
    constexpr uint32_t cb_offsets = get_named_compile_time_arg_val("cb_offsets");
    constexpr uint32_t cb_idx = get_named_compile_time_arg_val("cb_idx");
    constexpr uint32_t Wt = get_named_compile_time_arg_val("Wt");
    constexpr uint32_t block_size = get_named_compile_time_arg_val("block_size");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    using Split = RoutedExpertRmsNormSplit;

    constexpr uint32_t onetile = 1;
    constexpr uint32_t dst0 = 0;
    constexpr float inv_width = 1.0f / (Wt * tt::constants::TILE_WIDTH);

    DataflowBuffer x(cb_x);
    DataflowBuffer gamma(cb_gamma);
    DataflowBuffer scaler(cb_scaler);
    DataflowBuffer eps(cb_eps);
    DataflowBuffer x2(cb_x2);
    DataflowBuffer accumulate(cb_accumulate);
    DataflowBuffer ex2(cb_ex2);
    DataflowBuffer ex2pe(cb_ex2pe);
    DataflowBuffer fusion(cb_fusion);
    DataflowBuffer out(cb_out);
    DataflowBuffer counts(cb_counts);
    DataflowBuffer offsets(cb_offsets);
    DataflowBuffer idx(cb_idx);

    // Read by offset, popped whole per row.
    constexpr auto x_resident = ckl::input(
        cb_x,
        ckl::WaitPolicy::Upfront,
        ckl::PopPolicy::None,
        ckl::InputTileMapping::Block,
        ckl::DataFormatReconfig::Enabled,
        ckl::TileAddressing::Offset);

    compute_kernel_hw_startup(cb_x, cb_scaler, cb_x2);
    counts.wait_front(onetile);
    offsets.wait_front(onetile);
    idx.wait_front(onetile);
    scaler.wait_front(onetile);
    eps.wait_front(onetile);

    for (uint32_t e = 0; e < Split::num_experts; ++e) {
        uint32_t num_rows = 0;
        UNPACK(({
            const volatile tt_l1_ptr uint32_t* counts_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
                get_local_cb_interface(cb_counts).fifo_rd_ptr << 4);
            const volatile tt_l1_ptr uint32_t* offsets_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
                get_local_cb_interface(cb_offsets).fifo_rd_ptr << 4);
            const volatile tt_l1_ptr uint32_t* idx_ptr =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_idx).fifo_rd_ptr << 4);
            num_rows = Split::core_rows(counts_ptr, offsets_ptr, idx_ptr, e).count;
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, num_rows);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, num_rows);
        }));
        MATH(num_rows = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        PACK(num_rows = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)

        for (uint32_t r = 0; r < num_rows; ++r) {
            // mean(x^2)
            for (auto block : generic::blocks(Wt, block_size)) {
                const auto block_shape = ckl::IterationShape::tiles(block.size())
                                             .block_size(block.full_block_size(), ckl::BlockTailSync::FullBlock);
                ckl::eltwise_chain(
                    block_shape,
                    ckl::CopyTile<x_resident, ckl::Dst::D0>{x, block.start()},
                    ckl::Square<ckl::Dst::D0>{},
                    ckl::PackTile<ckl::output(cb_x2, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{
                        x2});

                tile_regs_acquire();
                if (!block.is_first()) {
                    accumulate.wait_front(onetile);
                    reconfig_data_format_srca(cb_accumulate);
                    copy_init(cb_accumulate);
                    copy_tile(cb_accumulate, 0, dst0);
                    accumulate.pop_front(onetile);
                }
                x2.wait_front(block.full_block_size());
                reconfig_data_format(cb_scaler, cb_x2);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler, cb_accumulate);
                for (auto i : block.local()) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler, i, 0, dst0);
                }
                x2.pop_front(block.full_block_size());
                const bool last_block = block.last() == Wt;
                if (last_block) {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(dst0, generic::bit_cast<uint32_t>(inv_width));
                }
                reduce_uninit();
                tile_regs_commit();
                tile_regs_wait();
                auto& row_sum = last_block ? ex2 : accumulate;
                row_sum.reserve_back(onetile);
                pack_reconfig_data_format(row_sum.get_id());
                pack_tile(dst0, row_sum.get_id());
                tile_regs_release();
                row_sum.push_back(onetile);
            }

            // rsqrt(mean(x^2) + eps)
            ckl::eltwise_chain(
                ckl::IterationShape::one_tile(),
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Add,
                    ckl::input(cb_ex2),
                    ckl::input(cb_eps, ckl::WaitPolicy::None, ckl::PopPolicy::None)>{ex2, eps},
                ckl::Rsqrt<ckl::Approx::Exact, ckl::Dst::D0>{},
                ckl::PackTile<ckl::output(cb_ex2pe)>{ex2pe});

            // x * rsqrt(mean(x^2) + eps) * gamma
            for (auto block : generic::blocks(Wt, block_size)) {
                const auto block_shape = ckl::IterationShape::tiles(block.size())
                                             .block_size(block.full_block_size(), ckl::BlockTailSync::FullBlock);
                ckl::eltwise_chain(
                    block_shape,
                    ckl::BinaryFpu<
                        ckl::BinaryFpuOp::Mul,
                        x_resident,
                        ckl::input(cb_ex2pe, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None)>{
                        x, ex2pe, block.start(), 0u},
                    ckl::PackTile<ckl::output(
                        cb_fusion, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{fusion});
                ckl::eltwise_chain(
                    block_shape,
                    ckl::BinaryFpu<
                        ckl::BinaryFpuOp::Mul,
                        ckl::input(
                            cb_fusion,
                            ckl::WaitPolicy::PerBlockSize,
                            ckl::PopPolicy::PerBlockSize,
                            ckl::InputTileMapping::Block),
                        ckl::input(
                            cb_gamma,
                            ckl::BroadcastDim::Row,
                            ckl::WaitPolicy::Upfront,
                            ckl::PopPolicy::None,
                            ckl::InputTileMapping::Block,
                            ckl::DataFormatReconfig::Enabled,
                            ckl::TileAddressing::Offset)>{fusion, gamma, 0u, block.start()},
                    ckl::PackTile<ckl::output(cb_out, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{
                        out});
            }
            ex2pe.pop_front(onetile);
            x.pop_front(row_tiles);
        }
        if (num_rows > 0) {
            gamma.pop_front(row_tiles);
        }
    }
    scaler.pop_front(onetile);
    eps.pop_front(onetile);
}
