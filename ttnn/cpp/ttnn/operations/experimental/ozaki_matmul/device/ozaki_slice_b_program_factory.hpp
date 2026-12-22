// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ozaki_slice_b_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct OzakiSliceBProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const OzakiSliceBParams& operation_attributes, const OzakiSliceBInputs& tensor_args, Tensor& output_tensor);
};

}  // namespace ttnn::operations::experimental::ozaki_matmul
