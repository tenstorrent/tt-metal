// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "concat_device_operation_types.hpp"

#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {

struct ConcatProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ConcatParams& operation_attributes, const ConcatInputs& tensor_args, Tensor& tensor_return_value);
};

// A tiled, interleaved, tile-aligned width concat with `runtime_rows` set: the program owns the full grid and the
// per-core page ranges are recomputed from the current row count on every cache hit, so one program serves every
// row count.
struct ConcatRuntimeRowsProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ConcatParams& operation_attributes, const ConcatInputs& tensor_args, Tensor& tensor_return_value);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const ConcatParams& operation_attributes,
        const ConcatInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// True when `ConcatRuntimeRowsProgramFactory` can serve the concat (the `runtime_rows` scope).
bool concat_runtime_rows_supported(
    const std::vector<Tensor>& input_tensors,
    uint32_t dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<ttnn::CoreRangeSet>& sub_core_grids);

}  // namespace ttnn::prim
