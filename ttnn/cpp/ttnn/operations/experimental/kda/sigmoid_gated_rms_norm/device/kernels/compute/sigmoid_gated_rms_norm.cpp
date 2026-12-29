// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <type_traits>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/activations.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

namespace ckl = compute_kernel_lib;

template <typename Buffer>
constexpr auto row_input(Buffer cb, ckl::PopPolicy pop = ckl::PopPolicy::AtEnd) {
    return ckl::input(cb, ckl::WaitPolicy::Upfront, pop, ckl::InputTileMapping::Block);
}

template <typename Buffer>
constexpr auto row_output(Buffer cb) {
    return ckl::output(cb, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd);
}

template <uint32_t Vt, uint32_t silu_gate, uint32_t gate_before_norm, uint32_t weight_rows>
TT_KERNEL void compute(uint32_t wi_start, uint32_t wi_count) {
    compute_kernel_hw_startup(dfb::x, dfb::scaler, dfb::out);
    DataflowBuffer x(dfb::x);
    DataflowBuffer gate(dfb::gate);
    DataflowBuffer weight(dfb::weight);
    DataflowBuffer tmp(dfb::tmp);
    DataflowBuffer stats(dfb::stats);
    DataflowBuffer epsilon(dfb::epsilon);
    DataflowBuffer inv(dfb::inv);
    DataflowBuffer norm(dfb::norm);
    DataflowBuffer out(dfb::out);
    DataflowBuffer scaler(dfb::scaler);
    using Activation = std::conditional_t<silu_gate, ckl::Silu<>, ckl::Sigmoid<>>;
    constexpr auto row = ckl::IterationShape::tiles(Vt).block_size(Vt);
    constexpr auto source = gate_before_norm ? dfb::norm : dfb::x;
    auto& values = gate_before_norm ? norm : x;
    constexpr auto eps = ckl::input(dfb::epsilon, ckl::WaitPolicy::None, ckl::PopPolicy::None);
    constexpr auto gamma = ckl::input(row_input(dfb::weight, ckl::PopPolicy::None), ckl::BroadcastDim::Row);
    constexpr auto inverse =
        ckl::input(dfb::inv, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd);
    scaler.wait_front(1);
    epsilon.wait_front(1);
    for (uint32_t i = 0; i < wi_count; ++i) {
        if constexpr (gate_before_norm) {
            ckl::eltwise_chain(
                row,
                ckl::CopyTile<row_input(dfb::gate)>{gate},
                Activation{},
                ckl::CopyTile<row_input(dfb::x), ckl::Dst::D1>{x},
                ckl::MulBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
                ckl::PackTile<row_output(dfb::norm)>{norm});
        }
        ckl::square<row_input(source, ckl::PopPolicy::None), row_output(dfb::tmp)>(row, values, tmp);
        ckl::reduce<
            ckernel::PoolType::AVG,
            ckernel::ReduceDim::REDUCE_ROW,
            dfb::tmp,
            dfb::scaler,
            dfb::stats,
            ckl::ReduceInputPolicy::BulkWaitBulkPop>(tmp, scaler, stats, ckl::ReduceInputBlockShape::row(Vt));
        // Preserve the FPU rounding of the row mean before adding the BF16 epsilon.
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(1),
            ckl::BinaryFpu<ckl::BinaryFpuOp::Add, ckl::input(dfb::stats), eps>{stats, epsilon},
            ckl::Rsqrt<>{},
            ckl::PackTile<ckl::output(dfb::inv)>{inv});
        if constexpr (gate_before_norm) {
            ckl::mul<row_input(dfb::norm), inverse, row_output(dfb::tmp)>(row, norm, inv, tmp);
            ckl::mul<row_input(dfb::tmp), gamma, row_output(dfb::out)>(row, tmp, weight, out);
        } else {
            ckl::mul<row_input(dfb::x), inverse, row_output(dfb::norm)>(row, x, inv, norm);
            ckl::mul<row_input(dfb::norm), gamma, row_output(dfb::tmp)>(row, norm, weight, tmp);
            // Keep the activated gate in FP32 until the final FPU multiply. DEST reuse rounds it to BF16.
            ckl::unary<Activation, row_input(dfb::gate), row_output(dfb::norm)>(row, gate, norm);
            ckl::mul<row_input(dfb::tmp), row_input(dfb::norm), row_output(dfb::out)>(row, tmp, norm, out);
        }
        if (i + 1 == wi_count || (wi_start + i + 1) % weight_rows == 0) {
            weight.pop_front(Vt);
        }
    }
}
