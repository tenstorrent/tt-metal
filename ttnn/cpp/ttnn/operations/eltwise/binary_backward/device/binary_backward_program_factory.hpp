// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "binary_backward_device_operation_types.hpp"

namespace ttnn::operations::binary_backward {

struct BinaryBackwardProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const BinaryBackwardParams& args, const BinaryBackwardInputs& tensor_args, std::vector<Tensor>& outputs);

    // Cache-hit re-apply of every tensor binding. The work split and every runtime arg follow from the hashed padded
    // volume alone, so the cache-miss values still hold and only the tensor arguments are returned. They are returned
    // by name rather than left to the adapter's index-based refresh, so an operand that aliased another on the miss
    // (e.g. input and other the same tensor) still binds its own tensor on a hit.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const BinaryBackwardParams& args,
        const BinaryBackwardInputs& tensor_args,
        std::vector<Tensor>& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::binary_backward
