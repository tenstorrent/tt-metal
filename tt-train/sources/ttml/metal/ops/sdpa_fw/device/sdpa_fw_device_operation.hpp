// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/ttnn_all_includes.hpp"
#include "sdpa_fw_device_operation_types.hpp"
#include "sdpa_fw_program_factory.hpp"

namespace ttml::metal::ops::sdpa_fw::device {

struct SDPAForwardDeviceOperation {
    using operation_attributes_t = ttml::metal::ops::sdpa_fw::device::operation_attributes_t;
    using tensor_args_t = ttml::metal::ops::sdpa_fw::device::tensor_args_t;
    using tensor_return_value_t = ttml::metal::ops::sdpa_fw::device::tensor_return_value_t;
    using spec_return_value_t = ttml::metal::ops::sdpa_fw::device::spec_return_value_t;
    using program_factory_t = std::variant<SDPAForwardProgramFactory, SDPAForwardPerDeviceProgramFactory>;

    // One program for the mesh, or one per device when the tile ranges are per device.
    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttml::metal::ops::sdpa_fw::device

namespace ttnn::prim {

ttml::metal::ops::sdpa_fw::device::SDPAForwardDeviceOperation::tensor_return_value_t ttml_sdpa_fw(
    const ttnn::Tensor& query_tensor,
    const ttnn::Tensor& key_tensor,
    const ttnn::Tensor& value_tensor,
    ttml::metal::AttentionMaskType mask_type = ttml::metal::AttentionMaskType::Causal,
    const std::optional<ttnn::Tensor>& mask = std::nullopt,
    const float dropout_probability = 0.0F,
    const bool return_intermediates = false,
    const ttml::metal::SDPAForwardProgramConfig& program_config = {},
    const std::optional<ttnn::Tensor>& preallocated_intermediate = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_output = std::nullopt,
    const std::optional<ttnn::Tensor>& gate = std::nullopt,
    const ttml::metal::DeviceTileRanges& key_tile_ranges = {});

}  // namespace ttnn::prim
