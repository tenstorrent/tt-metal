// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "transpose_device_operation_types.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>

#include <optional>

namespace ttnn::prim {

struct TransposeWHShardedRMProgramFactory {
    // How the compute kernel writes each output row. use_narrow_row: the narrow-row pack writes it straight into
    // the output shard. use_out_staging: full tile rows go into a staging buffer of 2 * Ht tiles, and the writer
    // copies each row into the shard at its row pitch. Neither: full tile rows go straight into the shard.
    struct OutputPath {
        bool use_narrow_row;
        bool use_out_staging;
    };
    static OutputPath select_output_path(const Tensor& input_tensor, uint32_t output_element_size);

    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const TransposeParams& operation_attributes, const TransposeInputs& tensor_args, Tensor& output_tensor);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const TransposeParams& operation_attributes,
        const TransposeInputs& tensor_args,
        Tensor& output_tensor,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::prim
