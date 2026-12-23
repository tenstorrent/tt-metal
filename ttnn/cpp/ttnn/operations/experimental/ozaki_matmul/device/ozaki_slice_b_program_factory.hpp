// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "ozaki_slice_b_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct OzakiSliceBSharedVariables {
    tt::tt_metal::KernelHandle reader_kernel_id{};
    tt::tt_metal::KernelHandle writer_kernel_id{};
    std::vector<CoreCoord> cores;
};

struct OzakiSliceBProgramFactory {
    using shared_variables_t = OzakiSliceBSharedVariables;
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const OzakiSliceBParams& operation_attributes,
        const OzakiSliceBInputs& tensor_args,
        Tensor& output_tensor);

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const OzakiSliceBParams& operation_attributes,
        const OzakiSliceBInputs& tensor_args,
        Tensor& output_tensor);
};

}  // namespace ttnn::operations::experimental::ozaki_matmul
