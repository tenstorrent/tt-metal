// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "clip_grads_device_operation_types.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::clip_grad_norm::device {

struct ClipGradsProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const ClipGradsAttributes& operation_attributes,
        const ClipGradsTensorArgs& tensor_args,
        ClipGradsTensorReturn& tensor_return_value);

    // Runs on every cache hit: max_norm is left out of the program hash, so this re-applies it and every buffer
    // address (partial sums, gradients, norm) on every core.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const ClipGradsAttributes& operation_attributes,
        const ClipGradsTensorArgs& tensor_args,
        ClipGradsTensorReturn& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

}  // namespace ttml::metal::ops::clip_grad_norm::device
