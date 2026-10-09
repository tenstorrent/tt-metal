// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/device/nlp_create_qkv_heads_device_operation_types.hpp"
#include "ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/device/nlp_create_qkv_heads_program_factory.hpp"

namespace ttnn::prim::qsr {

struct NlpCreateQkvHeadsDeviceOperation {
    using operation_attributes_t = NlpCreateQkvHeadsParams;
    using tensor_args_t = Tensor;
    using spec_return_value_t =
        std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor, Tensor>;
    using program_factory_t = std::variant<NlpCreateQkvHeadsProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

std::tuple<Tensor, Tensor, Tensor> nlp_create_qkv_heads(
    const Tensor& input_tensor,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    const std::optional<MemoryConfig>& memory_config);

}  // namespace ttnn::prim::qsr
