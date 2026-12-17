// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "metal/ttnn_all_includes.hpp"
#include "relay_planner.hpp"
#include "relay_sdpa_bw_device_operation_types.hpp"
#include "relay_sdpa_bw_program_factory.hpp"

namespace ttml::metal::ops::relay_sdpa_bw::device {

// Validates mask_type, query, key, layout feasibility, and runtime-arg load; shared by relay_sdpa_bw() and
// RelaySDPABackwardDeviceOperation.
RelayLoadSummary validate_relay_plan_inputs(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    std::optional<uint32_t> block_tiles,
    AttentionMaskType mask_type,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid = std::nullopt);

struct RelaySDPABackwardDeviceOperation {
    using operation_attributes_t = ttml::metal::ops::relay_sdpa_bw::device::operation_attributes_t;
    using tensor_args_t = ttml::metal::ops::relay_sdpa_bw::device::tensor_args_t;
    using tensor_return_value_t = ttml::metal::ops::relay_sdpa_bw::device::tensor_return_value_t;
    using spec_return_value_t = ttml::metal::ops::relay_sdpa_bw::device::spec_return_value_t;
    using program_factory_t = std::variant<RelaySDPABackwardProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttml::metal::ops::relay_sdpa_bw::device

namespace ttnn::prim {

// All query heads in one launch, each core group running its heads in turn (relay_assign_heads). dK, dV are
// (copies * B, Hk, S, d), copies = relay_grad_copies.
ttml::metal::ops::relay_sdpa_bw::device::RelaySDPABackwardDeviceOperation::tensor_return_value_t ttml_relay_sdpa_bw(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& score_seed,
    const ttnn::Tensor& row_scalar,
    std::optional<uint32_t> block_tiles = std::nullopt,
    ttml::metal::AttentionMaskType mask_type = ttml::metal::AttentionMaskType::Causal,
    const std::optional<ttnn::Tensor>& preallocated_grad_query = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_grad_key = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_grad_value = std::nullopt,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid = std::nullopt);

}  // namespace ttnn::prim
