// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "nlp_concat_heads_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

// Interleaved input and output with `runtime_rows` set: the program owns the full grid (or sub_core_grids) and
// each core derives its (row, head) block range on device from a common row count.
struct NLPConcatHeadsRuntimeRowsProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const NlpConcatHeadsParams& operation_attributes, const Tensor& input, Tensor& output);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const NlpConcatHeadsParams& operation_attributes,
        const Tensor& input,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::experimental::prim
