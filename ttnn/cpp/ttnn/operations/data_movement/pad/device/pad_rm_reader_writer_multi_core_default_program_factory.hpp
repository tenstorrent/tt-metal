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

    // On a cache hit, sets the kernels' common args (the sizes and the stick count) and rebinds the tensors. Each
    // core computes its sticks from these and its index, so the per-core args stay as set on the cache miss.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const PadParams& operation_attributes,
        const PadInputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// Returns true if the input and output are interleaved. The program then works for every size with the same
// row widths and last-dim pads, since its kernels get the sizes and the core split as runtime args.
bool pad_rm_default_is_shape_free(const PadParams& operation_attributes, const PadInputs& tensor_args);
}  // namespace ttnn::prim
