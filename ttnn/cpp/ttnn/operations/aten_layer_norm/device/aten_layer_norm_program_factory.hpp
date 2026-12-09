// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_layer_norm_device_operation_types.hpp"

namespace ttnn::operations::aten_layer_norm {

// The op's kernels, root-relative (CMakeLists.txt installs them at this path).
constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/aten_layer_norm/device/kernels/";

// gen_layer_norm's default_compute_kernel_config: the only config the op ever runs.
constexpr bool kMathApproxMode = false;
constexpr bool kFp32DestAccEn = true;
constexpr bool kDstFullSyncEn = false;

// create_descriptor plans once (detail::solve_plan, by const&) and emits the kernels in Plan::kernels order, so
// kernel index i of the cached Program is Plan::kernels[i]. override_runtime_arguments looks the same Plan up
// (no re-plan) and writes, per kernel by role, the common args the key leaves out: reader input / weight / bias
// addresses, writer output / weight / bias / mean / rstd addresses, compute epsilon bits. Per-core args (work
// split, wave chain, peers' NoC coordinates) are fixed by the key and never rewritten.
struct AtenLayerNormProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenLayerNormParams& attrs,
        const AtenLayerNormInputs& tensor_args,
        std::vector<std::optional<Tensor>>& outputs);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenLayerNormParams& attrs,
        const AtenLayerNormInputs& tensor_args,
        std::vector<std::optional<Tensor>>& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_layer_norm
