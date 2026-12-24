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

    // How many reader/writer pairs (1 to 3) the program runs. On Quasar that follows the work of the busiest core
    // and the L1 that is free for program buffers right now; other architectures always get 1. The L1 limit
    // changes with what lives in L1 while the tensor specs stay the same, so the program hash includes the answer.
    static uint32_t num_pairs(const ReshapeViewParams& operation_attributes, const Tensor& input);
};

// This factory runs a tiled reshape that keeps the last dim, from [A, R_in, C]
// to [B, R_out, C] for rank-3 tensors with standard 32x32 tiles. Each output
// row is one input row, in order. The kernels compute which input rows each
// output tile takes from the shapes, passed as runtime args, so it needs no
// host-built page map and no DRAM for one. For interleaved tensors its
// binaries do not depend on the shapes; a sharded tensor's accessor compiles
// its shard shape in. It runs only with TileReshapeMapMode::RUNTIME_ROWS.
// reshape.cpp's native_takes_row_factory keeps the calls this accepts away from
// codegen; both use reshape_tiled_rows_layout.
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

// Returns true when a row-factory program serves every shape with the same last
// dim. That needs runtime_rows, a tiled reshape that keeps the last dim, an
// interleaved input and output and no sub core grid. The program then runs on
// the whole grid, and the cores past the work get no tiles.
bool reshape_view_tiled_rows_is_shape_free(const ReshapeViewParams& operation_attributes, const Tensor& input);

}  // namespace ttnn::prim
