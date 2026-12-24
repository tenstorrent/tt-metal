// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "isunique_device_operation_types.hpp"
#include "isunique_program_factory.hpp"

namespace ttnn::experimental::prim {

struct IsUniqueDeviceOperation {
    using operation_attributes_t = IsUniqueParams;
    using tensor_args_t = IsUniqueInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<IsUniqueProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

Tensor isunique(
    const Tensor& input,
    std::optional<int32_t> dim,
    bool keepdim,
    const tt::tt_metal::MemoryConfig& output_memory_config,
    const std::optional<Tensor>& optional_output,
    tt::tt_metal::DataType value_dtype);

}  // namespace ttnn::experimental::prim
