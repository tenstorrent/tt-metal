// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/ttnn_all_includes.hpp"
#include "sdpa_bw_q_device_operation_types.hpp"
#include "sdpa_bw_q_program_factory.hpp"

namespace ttml::metal::ops::sdpa_bw::device {

struct SDPABackwardQDeviceOperation {
    using operation_attributes_t = q::operation_attributes_t;
    using tensor_args_t = q::tensor_args_t;
    using tensor_return_value_t = q::tensor_return_value_t;
    using spec_return_value_t = q::spec_return_value_t;
    using program_factory_t = std::variant<SDPABackwardQProgramFactory, SDPABackwardQPerDeviceProgramFactory>;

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

ttml::metal::ops::sdpa_bw::device::SDPABackwardQDeviceOperation::tensor_return_value_t ttml_sdpa_q_bw(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& attn_output,
    const ttnn::Tensor& query_tensor,
    const ttnn::Tensor& key_tensor,
    const ttnn::Tensor& value_tensor,
    ttml::metal::AttentionMaskType mask_type,
    const std::optional<ttnn::Tensor>& attn_mask,
    const ttnn::Tensor& intermediates,
    const float dropout_probability = 0.0F,
    // Unset: grad_query and u_scaler, plus grad_gate and the gated dO when a gate is given.
    const std::optional<ttml::metal::ops::sdpa_bw::device::q::SDPABackwardQOutputs>& outputs = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_grad_query = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_u_scaler = std::nullopt,
    const std::optional<ttnn::Tensor>& gate = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_grad_gate = std::nullopt,
    uint32_t heads_per_item = 0U,  // 0 = the program factory's pick
    const ttml::metal::DeviceTileRanges& key_tile_ranges = {});

}  // namespace ttnn::prim
