// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "swa_halo_attention_device_operation_types.hpp"
#include "swa_halo_attention_program_factory.hpp"

namespace ttnn::experimental::prim {

struct SwaHaloAttentionDeviceOperation {
    using operation_attributes_t = SwaHaloAttentionParams;
    using tensor_args_t = SwaHaloAttentionInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<SwaHaloAttentionProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

void check_swa_halo_attention_support_and_contract(
    const SwaHaloAttentionParams& attrs, const SwaHaloAttentionInputs& tensors);

Tensor swa_halo_attention_prim(const SwaHaloAttentionParams& attrs, const SwaHaloAttentionInputs& tensors);

}  // namespace ttnn::experimental::prim
