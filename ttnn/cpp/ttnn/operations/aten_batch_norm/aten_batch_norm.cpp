// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_batch_norm.hpp"

#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "device/aten_batch_norm_device_operation.hpp"

namespace ttnn {

std::tuple<Tensor, Tensor, Tensor> aten_batch_norm(
    const Tensor& x,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var,
    bool training,
    double momentum,
    double eps,
    const std::optional<MemoryConfig>& memory_config,
    const std::vector<std::optional<Tensor>>& output_tensors) {
    namespace output_index = operations::aten_batch_norm::output_index;
    using output_index::COUNT;
    if (!output_tensors.empty() && output_tensors.size() != COUNT) {
        throw std::invalid_argument(
            "aten_batch_norm: output_tensors must hold 3 entries (out, save_mean, save_invstd)");
    }
    const std::vector<std::optional<Tensor>> outputs =
        output_tensors.empty() ? std::vector<std::optional<Tensor>>(COUNT) : output_tensors;
    const operations::aten_batch_norm::AtenBatchNormParams params{
        .training = training,
        .momentum = momentum,
        .eps = eps,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    const operations::aten_batch_norm::AtenBatchNormInputs inputs{
        .x = x,
        .weight = weight,
        .bias = bias,
        .running_mean = running_mean,
        .running_var = running_var,
        .output_tensors = outputs,
    };
    // The framework allocates the outputs before it validates: refuse here first, with the Python's exceptions.
    operations::aten_batch_norm::check_support(params, inputs, memory_config.has_value());
    std::vector<Tensor> results = ttnn::prim::aten_batch_norm(params, inputs);
    return {
        std::move(results[output_index::OUT]),
        std::move(results[output_index::SAVE_MEAN]),
        std::move(results[output_index::SAVE_INVSTD])};
}

}  // namespace ttnn
