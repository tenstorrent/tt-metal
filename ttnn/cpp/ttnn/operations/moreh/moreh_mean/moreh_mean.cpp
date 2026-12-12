// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_mean.hpp"

#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/clone/clone.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include "ttnn/operations/moreh/moreh_mean/device/moreh_mean_device_operation.hpp"

namespace ttnn {

Tensor moreh_mean(
    const Tensor& input,
    const std::optional<std::variant<int64_t, ttsl::SmallVector<int64_t>>>& dim,
    const bool keepdim,
    const std::optional<uint32_t>& divisor,
    const std::optional<Tensor>& output,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    const auto rank = input.logical_shape().rank();
    auto dims = operations::get_dim(dim, rank);
    if (rank == 0) {
        TT_FATAL(
            dims.empty() || (dims.size() == 1 && (dims.front() == 0 || dims.front() == -1)),
            "moreh_mean: a rank 0 tensor accepts only dim 0 or -1.");
        if (output.has_value()) {
            TT_FATAL(output->logical_shape().rank() == 0, "moreh_mean: output must be rank 0 for a scalar input.");
            ttnn::copy(ttnn::unsqueeze_to_4D(input), ttnn::unsqueeze_to_4D(*output));
            return *output;
        }
        return ttnn::clone(input, std::nullopt, memory_config.value_or(input.memory_config()), compute_kernel_config);
    }
    std::sort(dims.begin(), dims.end());

    const bool empty_reduction = input.logical_volume() == 0;
    auto temp_input = input;
    for (uint32_t i = dims.size() - 1; i > 0; i--) {
        log_debug(tt::LogOp, "{}:{} dim {} keepdim {}", __func__, __LINE__, dims[i], keepdim);
        auto temp_output = ttnn::prim::moreh_mean(
            temp_input, dims[i], keepdim, divisor, std::nullopt, memory_config, compute_kernel_config, empty_reduction);
        temp_input = temp_output;
    }
    log_debug(tt::LogOp, "{}:{} dim {} keepdim {}", __func__, __LINE__, dims.front(), keepdim);
    return ttnn::prim::moreh_mean(
        temp_input, dims.front(), keepdim, divisor, output, memory_config, compute_kernel_config, empty_reduction);
}

}  // namespace ttnn
