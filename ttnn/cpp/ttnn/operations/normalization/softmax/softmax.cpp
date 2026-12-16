// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "softmax.hpp"

#include "device/softmax_operation_types.hpp"
#include "device/softmax_device_operation.hpp"

#include <algorithm>

#include <tt_stl/assert.hpp>
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/normalization/whole_padding_tiles.hpp"

constexpr float DEFAULT_SCALE_VALUE = 1.0f;

namespace ttnn {

Tensor softmax(
    const Tensor& input_tensor,
    int dim,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    // Constants
    const auto mem_config = memory_config.value_or(input_tensor.memory_config());
    const auto& input_shape = input_tensor.logical_shape();
    const int rank = static_cast<int>(input_shape.size());
    // A scalar has the single virtual axis 0 / -1, as in torch.
    const int dim_rank = std::max(rank, 1);
    const int dim_calculated = dim < 0 ? dim_rank + dim : dim;
    if (dim_calculated < 0 || dim_calculated >= dim_rank) {
        TT_THROW(
            "Dimension out of range (expected to be in range of [{}, {}], but got {})", -dim_rank, dim_rank - 1, dim);
    }

    // Early exit for empty tensors
    if ((rank == 0) || (input_tensor.logical_volume() == 0)) {
        return ttnn::full(
            input_shape,
            DEFAULT_SCALE_VALUE,
            input_tensor.dtype(),
            input_tensor.layout(),
            *input_tensor.device(),
            mem_config);
    }

    // Operation
    auto output_tensor = prim::softmax(
        operations::normalization::detail::on_default_tile_grid(input_tensor),
        static_cast<int8_t>(dim_calculated),
        mem_config,
        compute_kernel_config,
        numeric_stable,
        fast_and_approximate_mode);

    return output_tensor.reshape(input_shape);
}

Tensor scale_mask_softmax(
    const Tensor& input_tensor,
    std::optional<float> scale,
    const std::optional<const Tensor>& mask,
    const std::optional<MemoryConfig>& memory_config,
    bool is_causal_mask,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    // Constants
    const auto& input_shape = input_tensor.logical_shape();
    const auto rank = input_shape.size();

    // Early exit for empty tensors
    if ((rank == 0) || (input_tensor.logical_volume() == 0)) {
        return ttnn::full(
            input_shape,
            scale.value_or(DEFAULT_SCALE_VALUE),
            input_tensor.dtype(),
            input_tensor.layout(),
            *input_tensor.device(),
            memory_config);
    }

    // Operation
    using operations::normalization::detail::on_default_tile_grid;
    using operations::normalization::detail::operand_on_input_grid;
    const Tensor input_on_grid = on_default_tile_grid(input_tensor);
    auto input_tensor_4D = ttnn::unsqueeze_to_4D(input_on_grid);
    auto output_tensor = prim::scale_mask_softmax(
        input_tensor_4D,
        scale,
        mask.has_value() ? std::optional<const Tensor>(operand_on_input_grid(*mask, input_tensor, input_on_grid))
                         : std::nullopt,
        memory_config.value_or(input_tensor.memory_config()),
        is_causal_mask,
        compute_kernel_config,
        numeric_stable,
        fast_and_approximate_mode);

    return output_tensor.reshape(input_shape);
}

Tensor softmax_in_place(
    const Tensor& input_tensor,
    int dim,
    const SoftmaxProgramConfig& program_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    // Constants
    const auto& input_shape = input_tensor.logical_shape();
    const int rank = static_cast<int>(input_shape.size());
    // A scalar has the single virtual axis 0 / -1, as in torch.
    const int dim_rank = std::max(rank, 1);
    const int dim_calculated = dim < 0 ? dim_rank + dim : dim;
    if (dim_calculated < 0 || dim_calculated >= dim_rank) {
        TT_THROW(
            "Dimension out of range (expected to be in range of [{}, {}], but got {})", -dim_rank, dim_rank - 1, dim);
    }

    // Early exit for empty tensors
    if ((rank == 0) || (input_tensor.logical_volume() == 0)) {
        // Fill the tensor with the default scale value
        return ttnn::fill(input_tensor, DEFAULT_SCALE_VALUE);
    }

    // Operation
    auto input_tensor_4D = ttnn::unsqueeze_to_4D(input_tensor);
    auto output_tensor = prim::softmax_in_place(
        input_tensor_4D,
        static_cast<int8_t>(dim_calculated),
        program_config,
        compute_kernel_config,
        numeric_stable,
        fast_and_approximate_mode);

    return output_tensor.reshape(input_shape);
}

Tensor scale_mask_softmax_in_place(
    const Tensor& input_tensor,
    std::optional<float> scale,
    const std::optional<const Tensor>& mask,
    const SoftmaxProgramConfig& program_config,
    bool is_causal_mask,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    // Constants
    const auto& input_shape = input_tensor.logical_shape();
    const auto rank = input_shape.size();

    // Early exit for empty tensors
    if ((rank == 0) || (input_tensor.logical_volume() == 0)) {
        // Fill the tensor with the default scale value
        return ttnn::fill(input_tensor, scale.value_or(DEFAULT_SCALE_VALUE));
    }

    // Operation
    auto input_tensor_4D = ttnn::unsqueeze_to_4D(input_tensor);
    auto output_tensor = prim::scale_mask_softmax_in_place(
        input_tensor_4D,
        scale,
        mask,
        program_config,
        is_causal_mask,
        compute_kernel_config,
        numeric_stable,
        fast_and_approximate_mode);

    return output_tensor.reshape(input_shape);
}

Tensor scale_causal_mask_hw_dims_softmax_in_place(
    const Tensor& input_tensor,
    std::optional<float> scale,
    const std::optional<const Tensor>& mask,
    const SoftmaxProgramConfig& program_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    // Constants
    const auto& input_shape = input_tensor.logical_shape();
    const auto rank = input_shape.size();

    // Early exit for empty tensors
    if ((rank == 0) || (input_tensor.logical_volume() == 0)) {
        // Fill the tensor with 1.0f
        return ttnn::fill(input_tensor, scale.value_or(DEFAULT_SCALE_VALUE));
    }

    // Operation
    auto input_tensor_4D = ttnn::unsqueeze_to_4D(input_tensor);
    auto output_tensor = prim::scale_causal_mask_hw_dims_softmax_in_place(
        input_tensor_4D, scale, mask, program_config, compute_kernel_config, numeric_stable, fast_and_approximate_mode);

    return output_tensor.reshape(input_shape);
}

}  // namespace ttnn
