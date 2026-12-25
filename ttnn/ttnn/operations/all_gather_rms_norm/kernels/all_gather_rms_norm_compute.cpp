// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — worker compute.
//
// The per-element math follows ttnn.rms_norm's layernorm_large_tensor.cpp (RMSNORM, fp32 DEST, float32 reduction)
// step for step, with the same intermediate formats (Float32 CBs):
//   pass 1, per own row: x -> DEST, Square (SFPU), pack fp32 (stock XMM2); FPU reduce_tile SUM/ROW with the 1.0 scaler
//            accumulating in DEST -> this worker's partial sum of squares (fp32, column 0) -> writer -> hub -> fabric;
//   pass 2, per own row: SFPU row-reduce (ReduceFp32Mode::Accurate: exact fp32) of the stats tile whose columns are the
//            K partials of the row from every chip and column group, x (1/W) -> mean of squares (stock EX2);
//            + eps (FPU, stock's bf16 eps tile), Rsqrt exact -> 1/RMS, broadcast along the row (stock EX2PE);
//            x * (1/RMS) -> fp32 (stock: XMM * EX2PE, XMM is x exactly), then * gamma (row broadcast) -> output.
// Every chip and every column-group core builds the stats tile in the same column order and reduces it the same way,
// so all members of a group compute bit-identical 1/RMS for a row.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_x_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(1);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(3);
    constexpr uint32_t cb_x_squared = get_compile_time_arg_val(4);
    constexpr uint32_t cb_partial = get_compile_time_arg_val(5);
    constexpr uint32_t cb_stats = get_compile_time_arg_val(6);
    constexpr uint32_t cb_mean_sq = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rinv = get_compile_time_arg_val(8);
    constexpr uint32_t cb_rinv_bcast = get_compile_time_arg_val(9);
    constexpr uint32_t cb_normed = get_compile_time_arg_val(10);
    constexpr uint32_t cb_out_tiles = get_compile_time_arg_val(11);
    constexpr uint32_t has_gamma = get_compile_time_arg_val(12);
    constexpr uint32_t compute_block = get_compile_time_arg_val(13);
    constexpr uint32_t inv_w_bits = get_compile_time_arg_val(14);  // bits of 1.0f / W (true W, not padded)
    constexpr uint32_t partial_w = get_compile_time_arg_val(15);   // valid columns of the slice's last tile (0 = all)
    constexpr uint32_t scaler_tiles = partial_w > 0 ? 2 : 1;       // full (+ partial) scaler

    const uint32_t nrows = get_arg_val<uint32_t>(0);
    const uint32_t ncols = get_arg_val<uint32_t>(1);
    // this worker's columns end with the slice's partial last tile: scale it with the partial scaler
    const bool has_partial = partial_w > 0 && get_arg_val<uint32_t>(2) != 0;

    compute_kernel_hw_startup(cb_x_tiles, cb_scaler, cb_x_squared);

    DataflowBuffer x(cb_x_tiles), scaler(cb_scaler), eps(cb_eps), gamma(cb_gamma), xsq(cb_x_squared),
        partial(cb_partial), stats(cb_stats), mean_sq(cb_mean_sq), rinv(cb_rinv), rinv_b(cb_rinv_bcast),
        normed(cb_normed), out(cb_out_tiles);

    scaler.wait_front(scaler_tiles);
    eps.wait_front(1);

    // ---- pass 1: per-row partial sum of squares of this worker's columns ----
    for (uint32_t t = 0; t < nrows; ++t) {
        MaybeDeviceZoneScope("AGR-C-SQ-RED");
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(ncols).block_size(compute_block),
            ckl::CopyTile<ckl::input(
                cb_x_tiles,
                ckl::WaitPolicy::Upfront,
                ckl::PopPolicy::None,
                ckl::InputTileMapping::Block,
                ckl::DataFormatReconfig::Enabled,
                ckl::TileAddressing::Offset)>{x, t * ncols},
            ckl::Square<ckl::Dst::D0>{},
            ckl::PackTile<ckl::output(cb_x_squared, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>{xsq});
        ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, cb_x_squared, cb_scaler, cb_partial>(
            xsq,
            scaler,
            partial,
            ckl::ReduceInputBlockShape::row(ncols),
            ckl::ReduceInputMemoryLayout::contiguous(),
            ckl::NoAccumulation{},
            ckl::NoOp{},
            has_partial);
    }

    // ---- pass 2: combine the row's partials from every chip, normalize the own columns ----
    for (uint32_t t = 0; t < nrows; ++t) {
        {
            MaybeDeviceZoneScope("AGR-C-STATS");
            ckl::reduce<
                ckernel::PoolType::SUM,
                ckernel::ReduceDim::REDUCE_ROW,
                cb_stats,
                ckl::REDUCE_NO_AUXILIARY_CB,
                cb_mean_sq,
                ckl::ReduceInputPolicy::WaitAndPopPerTile,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                ::ReduceFp32Mode::Accurate,
                ckl::ReduceAlgorithm::Native,
                ckl::ReduceWithinTile::Collapse,
                inv_w_bits>(stats, stats, mean_sq, ckl::ReduceInputBlockShape::single());

            ckl::eltwise_chain(
                ckl::IterationShape::one_tile(),
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Add,
                    ckl::input(cb_mean_sq),
                    ckl::input(cb_eps, ckl::WaitPolicy::None, ckl::PopPolicy::None)>{mean_sq, eps},
                ckl::Rsqrt<ckl::Approx::Exact, ckl::Dst::D0>{},
                ckl::PackTile<ckl::output(cb_rinv)>{rinv});
            ckl::unary_bcast<ckl::BroadcastDim::Col, ckl::input(cb_rinv), ckl::output(cb_rinv_bcast)>(
                ckl::IterationShape::one_tile(), rinv, rinv_b);
        }
        MaybeDeviceZoneScope("AGR-C-NORM");
        for (uint32_t b = 0; b < ncols; b += compute_block) {
            const uint32_t n = (ncols - b) < compute_block ? (ncols - b) : compute_block;
            const auto shape = ckl::IterationShape::tiles(n).block_size(compute_block);
            if constexpr (has_gamma) {
                ckl::eltwise_chain(
                    shape,
                    ckl::BinaryFpu<
                        ckl::BinaryFpuOp::Mul,
                        ckl::input(
                            cb_x_tiles,
                            ckl::WaitPolicy::Upfront,
                            ckl::PopPolicy::None,
                            ckl::InputTileMapping::Block,
                            ckl::DataFormatReconfig::Enabled,
                            ckl::TileAddressing::Offset),
                        ckl::input(cb_rinv_bcast, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None)>{
                        x, rinv_b, t * ncols + b},
                    ckl::PackTile<ckl::output(
                        cb_normed, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{normed});
                ckl::eltwise_chain(
                    shape,
                    ckl::BinaryFpu<
                        ckl::BinaryFpuOp::Mul,
                        ckl::input(
                            cb_normed,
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
                            ckl::TileAddressing::Offset)>{normed, gamma, 0, b},
                    ckl::PackTile<ckl::output(
                        cb_out_tiles, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{out});
            } else {
                ckl::eltwise_chain(
                    shape,
                    ckl::BinaryFpu<
                        ckl::BinaryFpuOp::Mul,
                        ckl::input(
                            cb_x_tiles,
                            ckl::WaitPolicy::Upfront,
                            ckl::PopPolicy::None,
                            ckl::InputTileMapping::Block,
                            ckl::DataFormatReconfig::Enabled,
                            ckl::TileAddressing::Offset),
                        ckl::input(cb_rinv_bcast, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None)>{
                        x, rinv_b, t * ncols + b},
                    ckl::PackTile<ckl::output(
                        cb_out_tiles, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{out});
            }
        }
        rinv_b.pop_front(1);
    }

    x.pop_front(nrows * ncols);
    if constexpr (has_gamma) {
        gamma.pop_front(ncols);
    }
    scaler.pop_front(scaler_tiles);
    eps.pop_front(1);
}
