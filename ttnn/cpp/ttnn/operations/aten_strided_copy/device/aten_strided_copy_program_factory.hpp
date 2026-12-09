// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_strided_copy_device_operation_types.hpp"

namespace ttnn::operations::aten_strided_copy {

// One factory for every program kind: create_descriptor builds the solved plan (aten_strided_copy_planner.hpp)
// into a descriptor on a miss; override_runtime_arguments looks the same plan up and writes only the src / output
// addresses into the plan's address_slots (common args). Every other word is fixed by the default program key.
struct AtenStridedCopyProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenStridedCopyParams& params, const AtenStridedCopyInputs& inputs, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenStridedCopyParams& params,
        const AtenStridedCopyInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_strided_copy
