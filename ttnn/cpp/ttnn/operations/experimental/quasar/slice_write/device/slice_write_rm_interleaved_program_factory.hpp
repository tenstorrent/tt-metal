// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "slice_write_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim::qsr {

// Metal-2.0 (Quasar) row-major slice_write, interleaved input -> interleaved output. The reader copies the
// input sticks into a dataflow buffer; the writer drains it into the output at start_id + the padded-dim walk
// (reading back and rewriting whole output rows when the last dim is strided).
struct SliceWriteRMInterleavedProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value);
};

}  // namespace ttnn::prim::qsr
