// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include <vector>

#include "routed_expert_rms_norm_types.hpp"
#include "routed_expert_rms_norm_program_factory.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm {

struct RoutedExpertRmsNormDeviceOperation {
    using operation_attributes_t = RoutedExpertRmsNormParams;
    using tensor_args_t = RoutedExpertRmsNormInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;
    using program_factory_t = std::variant<RoutedExpertRmsNormProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm

namespace ttnn::prim {

ttnn::Tensor routed_expert_rms_norm(
    const ttnn::Tensor& y,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& gammas,
    float epsilon,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config);

}  // namespace ttnn::prim
