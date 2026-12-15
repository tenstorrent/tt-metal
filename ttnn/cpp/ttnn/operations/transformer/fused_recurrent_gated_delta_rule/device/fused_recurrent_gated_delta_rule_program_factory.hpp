// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "fused_recurrent_gated_delta_rule_device_operation_types.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct FusedRecurrentGatedDeltaRuleProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const FusedRecurrentGatedDeltaRuleParams& attrs,
        const FusedRecurrentGatedDeltaRuleInputs& in,
        std::vector<Tensor>& outputs);

    // Re-supplies the tensor bindings by name on every cache hit: o may be the caller's output_tensor and the state
    // output may be initial_state itself (in place, ring mode).
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const FusedRecurrentGatedDeltaRuleParams& attrs,
        const FusedRecurrentGatedDeltaRuleInputs& in,
        std::vector<Tensor>& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::prim
