// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_sdpa_fw_device_operation.hpp"

#include <tt-metalium/workload/legacy/host_api.hpp>

#include "metal/ops/common/ring_sdpa_utils.hpp"

namespace ttml::metal::ops::ring_sdpa_fw {

using namespace tt::tt_metal;
using namespace ttnn;

void RingSDPAFwDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const auto& chunk = tensor_args.chunk;
    validate_ring_attributes(attrs, chunk.query);
    validate_ring_load_balancing(attrs, chunk.query);
    const bool allow_unequal_seq_len = no_device_runs_causal(attrs) && attrs.load_balancing == RingLoadBalancing::None;
    validate_ring_qkv(chunk.query, chunk.key, chunk.value, allow_unequal_seq_len);
    validate_output_like_tensor(chunk.output, "Output", chunk.query, chunk.value);
    validate_intermediates_tensor(chunk.intermediates, chunk.query);
}

RingSDPAFwDeviceOperation::spec_return_value_t RingSDPAFwDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {
        .output = tensor_args.chunk.output.tensor_spec(),
        .intermediates = tensor_args.chunk.intermediates.tensor_spec()};
}

RingSDPAFwDeviceOperation::tensor_return_value_t RingSDPAFwDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {.output = tensor_args.chunk.output, .intermediates = tensor_args.chunk.intermediates};
}

std::vector<tt::tt_metal::TensorTopology> RingSDPAFwDeviceOperation::compute_output_topologies(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {tensor_args.chunk.output.tensor_topology(), tensor_args.chunk.intermediates.tensor_topology()};
}

}  // namespace ttml::metal::ops::ring_sdpa_fw

namespace ttnn::prim {

ttml::metal::ops::ring_sdpa_fw::RingSDPAFwDeviceOperation::tensor_return_value_t ttml_ring_sdpa_fw(
    ttml::metal::ops::ring_sdpa_fw::RingSDPAFwChunk chunk,
    uint32_t ring_size,
    uint32_t ring_axis,
    uint32_t step,
    ttml::metal::AttentionMaskType mask_type,
    ttml::metal::ops::ring_sdpa_fw::RingDirection ring_direction,
    ttml::metal::ops::RingLoadBalancing load_balancing) {
    using OperationType = ttml::metal::ops::ring_sdpa_fw::RingSDPAFwDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        .ring_size = ring_size,
        .ring_axis = ring_axis,
        .step = step,
        .mask_type = mask_type,
        .ring_direction = ring_direction,
        .load_balancing = load_balancing};

    auto tensor_args = OperationType::tensor_args_t{.chunk = std::move(chunk)};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
