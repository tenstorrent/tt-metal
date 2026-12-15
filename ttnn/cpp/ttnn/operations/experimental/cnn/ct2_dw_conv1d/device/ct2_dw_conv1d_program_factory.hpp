// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ct2_dw_conv1d_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim {

struct Ct2DwConv1dProgramFactory {
    struct shared_variables_t {
        std::vector<CoreCoord> cores;
        tt::tt_metal::KernelHandle reader_kernel_id = 0;
        tt::tt_metal::KernelHandle writer_kernel_id = 0;
        tt::tt_metal::KernelHandle compute_kernel_id = 0;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(
        const Ct2DwConv1dParams& operation_attributes,
        const Ct2DwConv1dInputs& tensor_args,
        Tensor& tensor_return_value);

    static void override_runtime_arguments(
        cached_program_t& cached_program,
        const Ct2DwConv1dParams& operation_attributes,
        const Ct2DwConv1dInputs& tensor_args,
        Tensor& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
