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

    // Whether the rings of two readers fit the L1 that is free for program buffers right now. On Quasar the
    // answer picks the reader count, and it changes with what lives in L1 while the tensor specs stay the same,
    // so the program hash includes it.
    static bool second_reader_fits_l1(const TilizeParams& operation_attributes, const TilizeInputs& tensor_args);
};
}  // namespace ttnn::prim
