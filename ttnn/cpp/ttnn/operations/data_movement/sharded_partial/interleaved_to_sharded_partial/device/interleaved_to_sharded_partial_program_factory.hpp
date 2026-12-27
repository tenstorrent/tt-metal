// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "ttnn/operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "interleaved_to_sharded_partial_op_types.hpp"

namespace ttnn::prim {

struct InterleavedToShardedPartialProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const InterleavedToShardedPartialParams& params, const Tensor& input, Tensor& output);

    // slice_index is excluded from the program hash, so a hit for a different slice must re-derive
    // starting_idx_h, and the input and output tensors must be re-bound; see the .cpp.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const InterleavedToShardedPartialParams& operation_attributes,
        const Tensor& input_tensor,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::prim
