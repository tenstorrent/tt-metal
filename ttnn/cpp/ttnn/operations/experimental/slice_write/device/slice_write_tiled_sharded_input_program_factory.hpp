// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "slice_write_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

struct SliceWriteTiledShardedInputProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value);
};

// This factory builds the tiled sharded-input program with runtime_shapes. Its
// key leaves out the start and the output's outer and spatial sizes and keeps
// only the output's channel count, so the program serves every slice of the
// same extent into outputs of any size. It clips the slice to the output's rows
// and tile columns, so the H and W ends may lie past the output. Every per-core
// arg is recomputed on a hit.
struct SliceWriteTiledShardedInputRuntimeShapesProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const SliceWriteParams& operation_attributes,
        const SliceWriteInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::experimental::prim
