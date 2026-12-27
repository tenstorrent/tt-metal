// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ozaki_slice_b_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct OzakiSliceBProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const OzakiSliceBParams& operation_attributes, const OzakiSliceBInputs& tensor_args, Tensor& output_tensor);
};

}  // namespace ttnn::operations::experimental::ozaki_matmul
