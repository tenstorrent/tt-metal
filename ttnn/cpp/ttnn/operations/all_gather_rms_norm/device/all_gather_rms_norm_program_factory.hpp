// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "all_gather_rms_norm_device_operation_types.hpp"

namespace ttnn::operations::all_gather_rms_norm {

// One program per mesh coordinate (create_descriptor takes the coordinate). Kernel order: agrn_args::kernel.
//   create_descriptor          cache miss: looks the mesh plan, mesh resources and the solved ProgramPlan up
//                              (planner, by const&) and builds this chip's program.
//   override_runtime_arguments cache hit: rewrites the tensor-address slots (worker common X/DST/OUT/GAMMA/BETA on
//                              the three worker kernels, port reader / sender DST_ADDR per port core, the gather_first
//                              X_ADDR) and re-points the tensor-backed CBs (X, X_STATS, OUT_BLOCK) by CB index, only
//                              when a value changed since the last hit. The key pins every other slot.
struct AllGatherRmsNormProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AllGatherRmsNormParams& attrs,
        const AllGatherRmsNormInputs& tensors,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AllGatherRmsNormParams& attrs,
        const AllGatherRmsNormInputs& tensors,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

}  // namespace ttnn::operations::all_gather_rms_norm
