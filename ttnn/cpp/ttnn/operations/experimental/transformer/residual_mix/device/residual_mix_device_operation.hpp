// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/experimental/transformer/residual_mix/device/residual_mix_device_operation_types.hpp"
#include "ttnn/operations/experimental/transformer/residual_mix/device/residual_mix_program_factory.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::prim {

struct ResidualMixDeviceOperation {
    using operation_attributes_t = ResidualMixParams;
    using tensor_args_t = ResidualMixInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = ResidualMixOutputs;
    using program_factory_t = std::variant<ResidualMixProgramFactory>;

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

std::vector<Tensor> residual_mix(
    const experimental::prim::ResidualMixParams& params, const experimental::prim::ResidualMixInputs& inputs);

}  // namespace ttnn::prim
