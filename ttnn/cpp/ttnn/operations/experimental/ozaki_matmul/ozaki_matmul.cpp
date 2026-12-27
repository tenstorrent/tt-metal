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
    bool transpose_b,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    TT_FATAL(
        weight_tensor.logical_volume() > 0,
        "ozaki_slice_weight: zero-volume weight_tensor is not supported, got {}",
        weight_tensor.logical_shape());
    auto [operation_attributes, tensor_args] =
        operations::experimental::ozaki_matmul::OzakiSliceBDeviceOperation::invoke(
            weight_tensor, num_slices_b, transpose_b, memory_config, sub_core_grids);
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
    bool transpose_a,
    bool transpose_b,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE && input_tensor.device() != nullptr,
        "ozaki_matmul: input_tensor must be on device");
    TT_FATAL(
        input_tensor.device()->arch() == tt::ARCH::BLACKHOLE,
        "ozaki_matmul is only supported on Blackhole architecture, got {}",
        input_tensor.device()->arch());
    TT_FATAL(
        input_tensor.logical_volume() > 0 && weight_tensor.logical_volume() > 0,
        "ozaki_matmul: zero-volume input ({}) or weight ({}) is not supported",
        input_tensor.logical_shape(),
        weight_tensor.logical_shape());

    const bool presliced = b_is_presliced.value_or(weight_tensor.dtype() == DataType::BFLOAT16);
    const auto act = operations::experimental::ozaki_matmul::parse_ozaki_activation(activation);

    if (!presliced) {
        const auto& input_shape = input_tensor.logical_shape();
        const auto& weight_shape = weight_tensor.logical_shape();
        TT_FATAL(input_shape.rank() >= 2 && weight_shape.rank() >= 2, "ozaki_matmul: inputs must have rank >= 2");
        uint32_t input_k = input_shape[-1];
        if (transpose_a) {
            input_k = input_shape[-2];
        }
        uint32_t weight_k = weight_shape[-2];
        if (transpose_b) {
            weight_k = weight_shape[-1];
        }
        TT_FATAL(
            weight_k == input_k,
            "ozaki_matmul: raw weight K dimension ({}) does not match input K ({})",
            weight_k,
            input_k);
    }

    bool use_inline_slice_b = false;
    Tensor b_input;
    if (presliced) {
        TT_FATAL(
            !transpose_b,
            "ozaki_matmul: transpose_b=True is only supported for unsliced FLOAT32 weight_tensor; "
            "pass transpose_b=True to ozaki_slice_weight when pre-slicing weights");
        b_input = weight_tensor;
    } else if (operations::experimental::ozaki_matmul::OzakiMatmulDeviceOperation::should_inline_slice_b(
                   input_tensor,
                   weight_tensor,
                   bias_tensor,
                   residual_tensor,
                   act,
                   num_slices_a,
                   num_slices_b,
                   max_bit_sum,
                   transpose_a,
                   transpose_b,
                   memory_config,
                   sub_core_grids)) {
        // Streaming path slices raw FP32 B on-the-fly in compute, avoiding the extra DRAM slice round-trip.
        use_inline_slice_b = true;
        b_input = weight_tensor;
    } else {
        b_input = ozaki_slice_weight(
            weight_tensor,
            num_slices_b,
            transpose_b,
            weight_tensor.memory_config(),
            sub_core_grids);
    }

    auto [operation_attributes, tensor_args] =
        operations::experimental::ozaki_matmul::OzakiMatmulDeviceOperation::invoke(
            input_tensor,
            b_input,
            bias_tensor,
            residual_tensor,
            act,
            num_slices_a,
            num_slices_b,
            max_bit_sum,
            transpose_a,
            memory_config,
            sub_core_grids,
            use_inline_slice_b,
            use_inline_slice_b && transpose_b);
    return ttnn::device_operation::launch<operations::experimental::ozaki_matmul::OzakiMatmulDeviceOperation>(
        operation_attributes, tensor_args);
}

}  // namespace ttnn::experimental
