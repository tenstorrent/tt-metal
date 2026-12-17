// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "pad_device_operation_types.hpp"

namespace ttnn::prim {

struct PadRmReaderWriterMultiCoreDefaultProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const PadParams& operation_attributes, const PadInputs& tensor_args, Tensor& output);

    // Sets the sizes and the stick count, the kernels' common args, on a hit, and rebinds the tensors. Each core
    // derives its sticks from them and its index, so the per-core args stay as the miss set them.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const PadParams& operation_attributes,
        const PadInputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// Returns true when the program can serve another size with the same row widths and pads of the last dim: an
// interleaved input and output. Its kernels take the sizes and the split over the cores as runtime args.
bool pad_rm_default_is_shape_free(const PadParams& operation_attributes, const PadInputs& tensor_args);
}  // namespace ttnn::prim
