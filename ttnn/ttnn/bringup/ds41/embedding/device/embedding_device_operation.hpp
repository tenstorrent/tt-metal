// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/tensor/tensor.hpp"

#include "embedding_device_operation_types.hpp"
#include "embeddings_fused_program_factory.hpp"
#include "embeddings_rm_program_factory.hpp"
#include "ttnn/types.hpp"

namespace ttnn::prim::bringup::ds41 {

struct EmbeddingsDeviceOperation {
    using operation_attributes_t = EmbeddingParams;
    using tensor_args_t = EmbeddingInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t =
        std::variant<EmbeddingsFusedProgramFactory, EmbeddingsRMProgramFactory, EmbeddingsServerOrderProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);
};

Tensor embedding(
    const Tensor& input_tensor_arg,
    const Tensor& weight_arg,
    bool tilized,
    EmbeddingsType embeddings_type,
    const std::optional<tt::tt_metal::MemoryConfig>& output_mem_config = std::nullopt,
    const std::optional<uint32_t>& pad_token = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    std::optional<tt::tt_metal::CoreCoord> max_grid = std::nullopt,
    std::optional<uint32_t> clamp_max = std::nullopt,
    uint32_t server_start = 0,
    uint32_t server_valid = 0,
    uint32_t index_stride = 1,
    const std::optional<Tensor>& keep = std::nullopt);

}  // namespace ttnn::prim::bringup::ds41
