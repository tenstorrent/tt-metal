// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/experimental/quasar/transformer/nlp_concat_heads/device/nlp_concat_heads_device_operation_types.hpp"
#include "ttnn/operations/experimental/quasar/transformer/nlp_concat_heads/device/nlp_concat_heads_program_factory.hpp"

namespace ttnn::prim::qsr {

struct NlpConcatHeadsDeviceOperation {
    using operation_attributes_t = NlpConcatHeadsParams;
    using tensor_args_t = Tensor;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<NlpConcatHeadsProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

Tensor nlp_concat_heads(const Tensor& input_tensor, const std::optional<MemoryConfig>& memory_config);

}  // namespace ttnn::prim::qsr
