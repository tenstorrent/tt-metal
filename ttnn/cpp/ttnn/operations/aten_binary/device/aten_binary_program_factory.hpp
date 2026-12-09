// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_binary_device_operation_types.hpp"
#include "aten_binary_planner.hpp"

namespace ttnn::operations::aten_binary {

// The PlanInputs of a call (shapes, pages, dtype, op, has_alpha, grid): shared by the factory and the device
// operation's validation (the lead-group refusal) so both solve the same plan.
planner::PlanInputs plan_inputs(const AtenBinaryParams& attrs, const AtenBinaryInputs& t);

// One program: reader + writer + compute over the flat work split. create_descriptor plans on a miss;
// override_runtime_arguments writes the common args (a / b / out addresses, alpha_word, b_word) on a hit.
struct AtenBinaryProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenBinaryParams& attrs, const AtenBinaryInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenBinaryParams& attrs,
        const AtenBinaryInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_binary
