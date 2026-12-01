// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/tensor/tensor.hpp"

#include "gdn_decode_device_operation_types.hpp"
#include "gdn_decode_program_factory.hpp"

namespace ttnn::prim {

// Returns o; the state input is updated in place.
struct GdnDecodeDeviceOperation {
    using operation_attributes_t = GdnDecodeParams;
    using tensor_args_t = GdnDecodeInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<GdnDecodeProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

Tensor gdn_decode(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& beta,
    const Tensor& g,
    const Tensor& state,
    float scale,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& mask = std::nullopt);

// gdn_decode with q, k and v read from the conv output qkv [1, B, C] bf16 (GdnDecodeParams::fused_qkv). With dt_bias
// and neg_exp_A, beta and g are the raw b and a (GdnDecodeParams::raw_gates).
Tensor gdn_decode_qkv(
    const Tensor& qkv,
    const Tensor& beta,
    const Tensor& g,
    const Tensor& state,
    float scale,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& mask = std::nullopt,
    const std::optional<Tensor>& dt_bias = std::nullopt,
    const std::optional<Tensor>& neg_exp_A = std::nullopt);

}  // namespace ttnn::prim
