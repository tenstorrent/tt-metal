// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/data_movement/reshape_view/device/reshape_device_operation_types.hpp"

namespace ttnn::prim {

struct ReshapeViewTiledProgramFactory {
    // create_program_artifacts() materializes the host-computed input-to-output
    // page-mapping tensor onto the device and carries the owning MeshTensor in the
    // artifact's op_owned_tensors, so its backing buffer outlives the cached program.
    // The mapping is fully determined by the hashed input/output shapes.
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ReshapeViewParams& operation_attributes,
        const ReshapeViewInputs& tensor_args,
        Tensor& tensor_return_value);
};

// Tiled reshape [A, R_in, C] -> [B, R_out, C] (rank 3, 32x32 tiles) that keeps
// the rows in order. The kernels get the shapes as runtime args, so there is no
// page map. Used only with RUNTIME_ROWS, on the calls native_takes_row_factory picks.
bool reshape_view_tiled_keeps_last_dim(const ReshapeViewParams& operation_attributes, const Tensor& input);
bool reshape_view_tiled_keeps_last_dim(
    const Tensor& input, const ttnn::Shape& output_shape, const ttnn::Shape& output_padded_shape);

// Whether a tensor has the layout the row factory's kernels index: TILE layout
// with standard 32x32 tiles of 16x16 faces, rank 2 or more, and its last two
// dims padded to whole tiles and no further. Upper dims aren't checked.
bool reshape_tiled_rows_layout(const Tensor& tensor);

struct ReshapeViewTiledRowsProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ReshapeViewParams& operation_attributes,
        const ReshapeViewInputs& tensor_args,
        Tensor& tensor_return_value);

    // Rebinds the tensors, and with reshape_view_tiled_rows_is_shape_free
    // recomputes every core's args.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const ReshapeViewParams& operation_attributes,
        const ReshapeViewInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// True when one row-factory program serves every shape with the same last dim:
// runtime_rows, last dim kept, interleaved input and output, no sub core grid.
bool reshape_view_tiled_rows_is_shape_free(const ReshapeViewParams& operation_attributes, const Tensor& input);

}  // namespace ttnn::prim
