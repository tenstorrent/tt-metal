// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "embedding_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {

// The fused tilized gather with an interleaved output, opted in with `runtime_rows`: the full grid (or
// sub_core_grids), every per-core block range derived on device from the index length carried as a
// runtime word.
struct EmbeddingsFusedRuntimeRowsProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const EmbeddingParams& operation_attributes, const EmbeddingInputs& tensor_args, Tensor& tensor_return_value);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const EmbeddingParams& operation_attributes,
        const EmbeddingInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::prim
