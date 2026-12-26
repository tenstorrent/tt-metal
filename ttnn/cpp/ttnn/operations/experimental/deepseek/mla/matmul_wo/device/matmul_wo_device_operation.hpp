// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tuple>
#include <variant>

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "matmul_wo_device_operation_types.hpp"

namespace ttnn::operations::experimental::deepseek::mla {

struct MatmulWOProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);
};

struct MatmulWODeviceOperation {
    using operation_attributes_t = deepseek::mla::operation_attributes_t;
    using tensor_args_t = deepseek::mla::tensor_args_t;
    using spec_return_value_t = deepseek::mla::spec_return_value_t;
    using tensor_return_value_t = deepseek::mla::tensor_return_value_t;
    using program_factory_t = std::variant<MatmulWOProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);

    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& input_tensor, const Tensor& w_tensor, const Tensor& output_tensor, uint32_t layer_id);
};

}  // namespace ttnn::operations::experimental::deepseek::mla

namespace ttnn::prim {

ttnn::Tensor matmul_wo(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& w_tensor,
    const ttnn::Tensor& output_tensor,
    uint32_t layer_id);

}  // namespace ttnn::prim
