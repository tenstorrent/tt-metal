// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_reduce_device_operation_types.hpp"

namespace ttnn::operations::aten_reduce {

// One program for every variant (last-dim keepdim / general / select / fold), planned by planner::get_plan.
// Kernels in ::aten_reduce::kernel_index order. A hit rewrites x's address (reader common X_ADDR), the primary
// output's (writer common OUT_ADDR) and, when there is one, the indices output's (writer general common IDX_ADDR); the
// key fixes everything else.
struct AtenReduceProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenReduceParams& attrs, const AtenReduceInputs& tensor_args, AtenReduceOutputs& outputs);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenReduceParams& attrs,
        const AtenReduceInputs& tensor_args,
        AtenReduceOutputs& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_reduce
