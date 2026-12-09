// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_pool_device_operation_types.hpp"
#include "aten_pool_planner.hpp"

namespace ttnn::operations::aten_pool {

// The plan key of a call (x's shape and dtype, the attributes, the device's grid and DRAM banks, the output's
// buffer type). Shared by the device operation (validation) and the factory.
PlanKey make_plan_key(const AtenPoolParams& attrs, const Tensor& input);

// One program per call: reader, writer, compute (kernel_index order) on the split_work_to_cores grid,
// units interleaved across cores (core k of N owns k, k + N, ...).
// outputs: [values] or [values, indices].
struct AtenPoolProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenPoolParams& attrs, const AtenPoolInputs& tensor_args, std::vector<Tensor>& outputs);

    // Writes the common address slots (reader X_ADDR / OUT_ADDR, writer OUT_ADDR / IDX_ADDR); the key pins
    // every per-core slot and compile-time arg.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenPoolParams& attrs,
        const AtenPoolInputs& tensor_args,
        std::vector<Tensor>& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_pool
