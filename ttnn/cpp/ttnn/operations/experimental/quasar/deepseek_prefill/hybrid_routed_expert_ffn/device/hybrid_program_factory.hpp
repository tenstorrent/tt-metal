// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "hybrid_routed_expert_ffn_types.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn {

// The per-core size of the L1 arena both passes' DFBs are laid over when the fused pass runs.
uint32_t hybrid_l1_arena_bytes(const tt::tt_metal::distributed::MeshDevice& device);

// Everything the op rejects, checked before anything is placed: the unified half validates what it
// will actually be handed.
void validate_arguments(const HybridRoutedExpertFfnParams& op, const HybridRoutedExpertFfnInputs& t);

// The routed expert alone: the unified half's program, the same on every chip.
struct HybridSoloProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const HybridRoutedExpertFfnParams& op, const HybridRoutedExpertFfnInputs& t, ttnn::Tensor& output);

    // Every tensor binding is refreshed on a cache hit; per-core args stay hashed.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const HybridRoutedExpertFfnParams& op,
        const HybridRoutedExpertFfnInputs& t,
        ttnn::Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& coord = std::nullopt);
};

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn
