// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/ttnn_all_includes.hpp"
#include "sdpa_bw_kv_device_operation_types.hpp"
#include "sdpa_bw_kv_program_factory.hpp"

namespace ttml::metal::ops::sdpa_bw::device {

struct SDPABackwardKVDeviceOperation {
    using operation_attributes_t = kv::operation_attributes_t;
    using tensor_args_t = kv::tensor_args_t;
    using tensor_return_value_t = kv::tensor_return_value_t;
    using spec_return_value_t = kv::spec_return_value_t;
    using program_factory_t = std::variant<SDPABackwardKVProgramFactory, SDPABackwardKVPerDeviceProgramFactory>;

    // One program for the mesh, or one per device when the tile ranges are per device.
    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttml::metal::ops::sdpa_bw::device

namespace ttnn::prim {

ttml::metal::ops::sdpa_bw::device::SDPABackwardKVDeviceOperation::tensor_return_value_t ttml_sdpa_kv_bw(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& query_tensor,
    const ttnn::Tensor& key_tensor,
    const ttnn::Tensor& value_tensor,
    ttml::metal::AttentionMaskType mask_type,
    const std::optional<ttnn::Tensor>& attn_mask,
    const ttnn::Tensor& intermediates,
    const std::optional<ttnn::Tensor>& u_scaler,
    const float dropout_probability = 0.0F,
    const ttml::metal::ops::sdpa_bw::device::kv::SDPABackwardKVOutputs& outputs = {},
    const std::optional<ttnn::Tensor>& preallocated_grad_key = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_grad_value = std::nullopt,
    uint32_t kv_rows_per_item = 0U,  // 0 = the program factory's pick
    const ttml::metal::DeviceTileRanges& query_tile_ranges = {},
    uint32_t partial_slots = 1U);

}  // namespace ttnn::prim
