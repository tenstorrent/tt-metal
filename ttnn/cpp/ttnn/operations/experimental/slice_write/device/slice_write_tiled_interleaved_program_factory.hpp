// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "slice_write_device_operation_types.hpp"
#include "ttnn/distributed/types.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::experimental::prim {

struct SliceWriteTiledInterleavedProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value);

    // compute_program_hash omits slice_start/slice_end for this factory, so writer start offsets and
    // per-dimension indices are recomputed on every cache hit here.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const SliceWriteParams& operation_attributes,
        const SliceWriteInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& coord = std::nullopt);
};

}  // namespace ttnn::experimental::prim
