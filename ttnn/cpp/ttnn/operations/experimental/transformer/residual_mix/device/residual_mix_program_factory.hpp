// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/experimental/transformer/residual_mix/device/residual_mix_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

struct ResidualMixProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ResidualMixParams& params, const ResidualMixInputs& inputs, ResidualMixOutputs& outputs);

    // Coefficients vary by layer, so every cache hit must rebind the active triples and the tensor addresses.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const ResidualMixParams& params,
        const ResidualMixInputs& inputs,
        ResidualMixOutputs& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::experimental::prim
