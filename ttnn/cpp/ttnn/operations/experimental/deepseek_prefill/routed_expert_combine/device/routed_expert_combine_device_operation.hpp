// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "routed_expert_combine_program_factory.hpp"
#include "routed_expert_combine_types.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine {

struct RoutedExpertCombineDeviceOperation {
    using operation_attributes_t = RoutedExpertCombineParams;
    using tensor_args_t = RoutedExpertCombineInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;
    using program_factory_t = std::variant<RoutedExpertCombineProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine

namespace ttnn::prim {

ttnn::Tensor routed_expert_combine(
    const ttnn::operations::experimental::deepseek_prefill::routed_expert_combine::RoutedExpertCombineParams& params,
    const ttnn::operations::experimental::deepseek_prefill::routed_expert_combine::RoutedExpertCombineInputs& inputs);

}  // namespace ttnn::prim
