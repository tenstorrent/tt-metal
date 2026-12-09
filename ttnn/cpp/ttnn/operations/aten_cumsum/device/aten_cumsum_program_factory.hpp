// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_cumsum_device_operation_types.hpp"
#include "aten_cumsum_planner.hpp"

namespace ttnn::operations::aten_cumsum {

// Builds the PlanInputs of a call (x's shape, dims, dtypes, the device grid); shared by the factory, the hook and
// the device operation.
PlanInputs plan_inputs(const AtenCumsumParams& attrs, const Tensor& x);

// One factory: the plan's regime picks the stream program (reader / writer / compute of aten_cumsum_*.cpp) or the
// outer-slab program (aten_cumsum_outer_slab_*.cpp); kernels pushed in aten_cumsum::kernel order.
//   create_descriptor          a miss: plans (solve_plan), CBs, semaphores, the Mcast, every argument;
//   override_runtime_arguments a hit: the common address slots, the row split's per-core tail address slots
//                              (alt / compact), nothing else (the key fixes the plan).
struct AtenCumsumProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenCumsumParams& attrs, const AtenCumsumInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenCumsumParams& attrs,
        const AtenCumsumInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_cumsum
