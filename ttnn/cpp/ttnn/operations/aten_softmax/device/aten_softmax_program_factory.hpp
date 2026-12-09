// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_softmax_device_operation_types.hpp"
#include "aten_softmax_planner.hpp"

namespace ttnn::operations::aten_softmax {

// The planner's inputs for a call (shapes, dtypes' page sizes, the grid, the L1 budget, the knobs). Shared by the
// factory and the device operation's miss validation.
planner::PlanInputs plan_inputs(const AtenSoftmaxParams& attrs, const AtenSoftmaxInputs& t);

// One factory for every regime: the regime only changes the plan, the CBs and the kernels' compile-time args.
//   create_descriptor          on a miss: solve_plan, CBs, reader / writer / compute (aten_softmax::kernel order),
//                              the gather semaphore and multicast on exchange regimes.
//   override_runtime_arguments on a hit: rewrites per-core slot 0 (reader X_ADDR, writer OUT_ADDR) on every core
//                              with args; everything else is pinned by the key.
struct AtenSoftmaxProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenSoftmaxParams& attrs, const AtenSoftmaxInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenSoftmaxParams& attrs,
        const AtenSoftmaxInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_softmax
