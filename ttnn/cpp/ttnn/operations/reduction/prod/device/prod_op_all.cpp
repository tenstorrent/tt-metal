// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "prod_op_all.hpp"
#include "prod_all_device_operation.hpp"

#include <ttnn/operations/functions.hpp>

namespace tt::operations::primary {

ttnn::Tensor prod_all(
    const ttnn::Tensor& input,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    bool fast_and_approximate_mode) {
    ttnn::Tensor result =
        ttnn::prim::prod_all(input, output_mem_config, compute_kernel_config, fast_and_approximate_mode);
    if (input.dtype() == tt::tt_metal::DataType::BFLOAT16) {
        return ttnn::prod_result_computation_WH_B0<bfloat16>(
            result, tt::tt_metal::DataType::BFLOAT16, result.layout(), result.device(), output_mem_config);
    }
    return ttnn::prod_result_computation_WH_B0<float>(
        result, tt::tt_metal::DataType::FLOAT32, result.layout(), result.device(), output_mem_config);
}

}  // namespace tt::operations::primary
