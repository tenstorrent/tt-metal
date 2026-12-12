// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_sum.hpp"

#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/clone/clone.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include "ttnn/operations/moreh/moreh_sum/device/moreh_sum_device_operation.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"

namespace ttnn {

Tensor moreh_sum(
    const Tensor& input,
    const std::optional<std::variant<int64_t, ttsl::SmallVector<int64_t>>>& dim,
    const bool keepdim,
    const std::optional<Tensor>& output,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    const auto rank = input.logical_shape().rank();
    auto dims = operations::get_dim(dim, rank);
    if (rank == 0) {
        TT_FATAL(
            dims.empty() || (dims.size() == 1 && (dims.front() == 0 || dims.front() == -1)),
            "moreh_sum: a rank 0 tensor accepts only dim 0 or -1.");
        if (output.has_value()) {
            TT_FATAL(output->logical_shape().rank() == 0, "moreh_sum: output must be rank 0 for a scalar input.");
            ttnn::copy(ttnn::unsqueeze_to_4D(input), ttnn::unsqueeze_to_4D(*output));
            return *output;
        }
        return ttnn::clone(input, std::nullopt, memory_config.value_or(input.memory_config()), compute_kernel_config);
    }
    std::sort(dims.begin(), dims.end());

    if (input.logical_shape().rank() == 1 && dims.size() == 1 && dims.front() == 0) {
        const auto input_width = input.logical_shape()[0];
        auto rank_2_input = ttnn::reshape(input, ttnn::Shape({1, input_width}));
        auto reduced =
            ttnn::prim::moreh_sum(rank_2_input, /*dim=*/1, keepdim, output, memory_config, compute_kernel_config);
        return output.has_value() ? reduced : ttnn::reshape(reduced, ttnn::Shape({1}));
    }

    auto temp_input = input;
    for (uint32_t i = dims.size() - 1; i > 0; i--) {
        log_debug(tt::LogOp, "{}:{} dim {} keepdim {}", __func__, __LINE__, dims[i], keepdim);
        auto temp_output =
            ttnn::prim::moreh_sum(temp_input, dims[i], keepdim, std::nullopt, memory_config, compute_kernel_config);
        temp_input = temp_output;
    }
    log_debug(tt::LogOp, "{}:{} dim {} keepdim {}", __func__, __LINE__, dims.front(), keepdim);
    return ttnn::prim::moreh_sum(temp_input, dims.front(), keepdim, output, memory_config, compute_kernel_config);
}

}  // namespace ttnn
