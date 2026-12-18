// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "typecast_device_op_types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/distributed/types.hpp"

namespace ttnn::prim {

struct TypecastProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const TypecastParams& args, const TypecastInputs& tensor_args, Tensor& output);

    // Rewrites the page counts and start pages on a hit at another shape, and
    // rebinds the tensors.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const TypecastParams& args,
        const TypecastInputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// Returns true when a tile program can serve another shape of the same rank.
bool typecast_tile_is_shape_free(const TypecastParams& args, const TypecastInputs& tensor_args);

struct TypecastSubgridProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const TypecastParams& args, const TypecastInputs& tensor_args, Tensor& output);
};

}  // namespace ttnn::prim
