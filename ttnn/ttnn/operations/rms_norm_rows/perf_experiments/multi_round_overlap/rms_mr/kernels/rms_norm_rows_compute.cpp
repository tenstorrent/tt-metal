// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm_rows compute. One block (block_rows x block_cols) per core, four named block operations:
//   square_accumulate : sq_partial[r] = sum_c x[r,c]^2      (FPU mul, DEST accumulation per row, fp32)
//   scale_by_gamma    : xg = x * gamma (row broadcast)      (runs while the partial exchange is in flight)
//   combine_rstd      : rstd[r] = rsqrt(sum_peers(gather[r,:]) / W + eps)   (TileSum reduce + SFPU post op)
//   normalize_store   : out = xg * rstd (column broadcast)  -> bf16, rounded once
// All phases are kernel_lib helpers; no raw tile_regs / pack loops.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "rms_norm_rows_zones.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sq_partial = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gather = get_compile_time_arg_val(3);
    constexpr uint32_t cb_aux_zero = get_compile_time_arg_val(4);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(5);
    constexpr uint32_t cb_xg = get_compile_time_arg_val(6);
    constexpr uint32_t cb_out = get_compile_time_arg_val(7);
    constexpr uint32_t num_col_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t inv_width_bits = get_compile_time_arg_val(9);
    constexpr uint32_t epsilon_bits = get_compile_time_arg_val(10);

    const uint32_t block_rows = get_arg_val<uint32_t>(0);
    const uint32_t block_cols = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq_partial);

    DataflowBuffer x(cb_x);
    DataflowBuffer gamma(cb_gamma);
    DataflowBuffer sq_partial(cb_sq_partial);
    DataflowBuffer gather(cb_gather);
    DataflowBuffer aux_zero(cb_aux_zero);
    DataflowBuffer rstd(cb_rstd);
    DataflowBuffer xg(cb_xg);
    DataflowBuffer out(cb_out);

    // multi_round_overlap: one combine round per tile-row. Software-pipelined by one round:
    //   square+gamma(0); for k: { square+gamma(k+1); rstd(k); normalize(k) }
    // so round k+1's partial is already on its way to the peers while round k's rstd waits / normalizes, and the
    // writer streams round k's output while the reader keeps landing later rows.
    const auto row = ckl::IterationShape::grid(1, block_cols);

    auto square_gamma = [&]() {
        {
            MaybeDeviceZoneScope("CO-square");
            ckl::eltwise_chain(
                row,
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Mul,
                    ckl::input(cb_x, ckl::WaitPolicy::Cumulative, ckl::PopPolicy::None, ckl::InputTileMapping::Block),
                    ckl::input(cb_x, ckl::WaitPolicy::Cumulative, ckl::PopPolicy::None, ckl::InputTileMapping::Block),
                    ckl::Dst::D0,
                    ckl::DestAccumulation::PerRow>{x, x},
                ckl::PackTile<ckl::output(
                    cb_sq_partial,
                    ckl::ReservePolicy::PerOuter,
                    ckl::PushPolicy::PerOuter,
                    ckl::DataFormatReconfig::Enabled,
                    ckl::TileAddressing::Direct,
                    ckl::DestAccumulation::PerRow)>{sq_partial});
        }
        {
            MaybeDeviceZoneScope("CO-gamma");
            ckl::eltwise_chain(
                row,
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Mul,
                    ckl::input(cb_x, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                    ckl::input(
                        cb_gamma,
                        ckl::BroadcastDim::Row,
                        ckl::WaitPolicy::Upfront,
                        ckl::PopPolicy::None,
                        ckl::InputTileMapping::Row)>{x, gamma},
                ckl::PackTile<ckl::output(cb_xg)>{xg});
        }
    };

    auto rstd_normalize = [&]() {
        {
            MaybeDeviceZoneScope("CO-rstd");
            ckl::reduce<
                ckernel::PoolType::SUM,
                ckernel::ReduceDim::REDUCE_ROW,
                cb_gather,
                cb_aux_zero,
                cb_rstd,
                ckl::ReduceInputPolicy::BulkWaitBulkPop,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                ReduceFp32Mode::Fast,
                ckl::ReduceAlgorithm::TileSum,
                ckl::ReduceWithinTile::Collapse,
                inv_width_bits>(
                gather,
                aux_zero,
                rstd,
                ckl::ReduceInputBlockShape::of(1, num_col_blocks),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::NoAccumulation{},
                [](uint32_t dst) {
                    binop_with_scalar_tile_init();
                    add_unary_tile(dst, epsilon_bits);
                    rsqrt_tile_init();
                    rsqrt_tile(dst);
                });
        }
        {
            MaybeDeviceZoneScope("CO-normalize");
            ckl::eltwise_chain(
                row,
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Mul,
                    ckl::input(cb_xg, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                    ckl::input(
                        cb_rstd,
                        ckl::BroadcastDim::Col,
                        ckl::WaitPolicy::Upfront,
                        ckl::PopPolicy::AtEnd,
                        ckl::InputTileMapping::Col)>{xg, rstd},
                ckl::PackTile<ckl::output(cb_out)>{out});
        }
    };

    square_gamma();
    for (uint32_t k = 0; k < block_rows; ++k) {
        if (k + 1 < block_rows) {
            square_gamma();
        }
        rstd_normalize();
    }
    gamma.pop_front(block_cols);
    aux_zero.pop_front(ckl::reduce_auxiliary_tile_count(false));
}
