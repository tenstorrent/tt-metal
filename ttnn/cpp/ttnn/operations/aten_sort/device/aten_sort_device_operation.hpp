// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_sort_device_operation_types.hpp"
#include "aten_sort_program_factory.hpp"

namespace ttnn::operations::aten_sort {

// The public entry checks the support contract before launch. Every attribute is structural; the key is the
// attributes and x's spec (compute_program_hash), and a hit re-checks only the preallocated outputs.
struct AtenSortDeviceOperation {
    using operation_attributes_t = AtenSortParams;
    using tensor_args_t = AtenSortInputs;
    using spec_return_value_t = AtenSortSpecs;
    using tensor_return_value_t = AtenSortOutputs;
    using program_factory_t = std::variant<AtenSortProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::aten_sort

namespace ttnn::prim {

std::vector<Tensor> aten_sort(
    const Tensor& input,
    const std::optional<Tensor>& values_output,
    const std::optional<Tensor>& indices_output,
    const ttnn::operations::aten_sort::AtenSortParams& params);

}  // namespace ttnn::prim
