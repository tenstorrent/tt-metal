// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "tilize_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct TilizeMultiCoreDefaultProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const TilizeParams& operation_attributes, const TilizeInputs& tensor_args, Tensor& tensor_return_value);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const TilizeParams& operation_attributes,
        const TilizeInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);

    // How many reader threads the program runs: 2 on Quasar when the work per core, the block and the L1 that is
    // free for program buffers right now all allow a second one, otherwise 1. The L1 condition changes with what
    // lives in L1 while the tensor specs stay the same, so the program hash includes the answer.
    static uint32_t num_reader_threads(const TilizeParams& operation_attributes, const TilizeInputs& tensor_args);
};
}  // namespace ttnn::prim
