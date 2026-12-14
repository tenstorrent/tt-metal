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

// Runs a tiled reshape from [A, R_in, C] to [B, R_out, C] (rank 3, 32x32 tiles)
// in which each output row is one input row, in order. The kernels compute each
// output tile's input rows from the shapes, passed as runtime args, so there is
// no page map. For interleaved tensors the binaries are the same for every
// shape. It runs only with TileReshapeMapMode::RUNTIME_ROWS, on the calls that
// native_takes_row_factory in reshape.cpp selects.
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
};

}  // namespace ttnn::prim
