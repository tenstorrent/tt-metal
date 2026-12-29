// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "unified_routed_expert_ffn_types.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::unified_routed_expert_ffn {

struct UnifiedRoutedExpertFfnProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const UnifiedRoutedExpertFfnParams& operation_attributes,
        const UnifiedRoutedExpertFfnInputs& tensor_args,
        Tensor& tensor_return_value);

    // Every tensor binding is refreshed on a cache hit; per-core args stay hashed.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const UnifiedRoutedExpertFfnParams& operation_attributes,
        const UnifiedRoutedExpertFfnInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& coord = std::nullopt);
};

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::unified_routed_expert_ffn
