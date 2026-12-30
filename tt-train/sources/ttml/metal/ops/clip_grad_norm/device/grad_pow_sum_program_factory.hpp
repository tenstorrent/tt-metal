// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "grad_pow_sum_device_operation_types.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::clip_grad_norm::device {

struct GradPowSumProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const GradPowSumAttributes& operation_attributes,
        const GradPowSumTensorArgs& tensor_args,
        GradPowSumTensorReturn& tensor_return_value);

    // Runs on every cache hit. p is in the program hash, so the buffer addresses (gradients and output) are the only
    // per-call state: this rewrites them on every core.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const GradPowSumAttributes& operation_attributes,
        const GradPowSumTensorArgs& tensor_args,
        GradPowSumTensorReturn& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

}  // namespace ttml::metal::ops::clip_grad_norm::device
