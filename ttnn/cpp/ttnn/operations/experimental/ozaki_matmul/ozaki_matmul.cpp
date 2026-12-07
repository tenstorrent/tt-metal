// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul.hpp"
#include "device/ozaki_matmul_device_operation.hpp"
#include "device/ozaki_slice_b_device_operation.hpp"

namespace ttnn::experimental {

ttnn::Tensor ozaki_slice_weight(
    const ttnn::Tensor& weight_tensor,
    uint32_t num_slices_b,
    uint32_t bits_b,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    auto [operation_attributes, tensor_args] =
        operations::experimental::ozaki_matmul::OzakiSliceBDeviceOperation::invoke(
            weight_tensor, num_slices_b, bits_b, memory_config, sub_core_grids);
    return ttnn::device_operation::launch<operations::experimental::ozaki_matmul::OzakiSliceBDeviceOperation>(
        operation_attributes, tensor_args);
}

ttnn::Tensor ozaki_matmul(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    const std::optional<ttnn::Tensor>& bias_tensor,
    const std::optional<ttnn::Tensor>& residual_tensor,
    const std::optional<std::string>& activation,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t max_bit_sum,
    std::optional<bool> b_is_presliced,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    const bool presliced = b_is_presliced.value_or(weight_tensor.dtype() == DataType::BFLOAT16);
    const auto act = operations::experimental::ozaki_matmul::parse_ozaki_activation(activation);

    Tensor b_sliced = presliced
                          ? weight_tensor
                          : ozaki_slice_weight(
                                weight_tensor,
                                num_slices_b,
                                operations::experimental::ozaki_matmul::kDefaultBitsB,
                                weight_tensor.memory_config(),
                                sub_core_grids);

    auto [operation_attributes, tensor_args] =
        operations::experimental::ozaki_matmul::OzakiMatmulDeviceOperation::invoke(
            input_tensor,
            b_sliced,
            bias_tensor,
            residual_tensor,
            act,
            num_slices_a,
            num_slices_b,
            max_bit_sum,
            memory_config,
            sub_core_grids);
    return ttnn::device_operation::launch<operations::experimental::ozaki_matmul::OzakiMatmulDeviceOperation>(
        operation_attributes, tensor_args);
}

}  // namespace ttnn::experimental
