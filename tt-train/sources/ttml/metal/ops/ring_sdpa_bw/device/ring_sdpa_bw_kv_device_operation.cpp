// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_sdpa_bw_kv_device_operation.hpp"

#include <fmt/core.h>

#include <tt-metalium/workload/legacy/host_api.hpp>

#include "metal/ops/common/ring_sdpa_utils.hpp"

namespace ttml::metal::ops::ring_sdpa_bw::kv {

using namespace tt::tt_metal;
using namespace ttnn;

void RingSDPABwKVDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const auto& chunk = tensor_args.chunk;
    validate_ring_attributes(attrs, chunk.query);
    validate_ring_load_balancing(attrs, chunk.query);
    const bool allow_unequal_seq_len = no_device_runs_causal(attrs) && attrs.load_balancing == RingLoadBalancing::None;
    validate_ring_qkv(chunk.query, chunk.key, chunk.value, allow_unequal_seq_len);
    validate_output_like_tensor(chunk.grad_output, "Grad output", chunk.query, chunk.value);
    validate_intermediates_tensor(chunk.intermediates, chunk.query);
    validate_grad_like_tensor(chunk.grad_key, "Grad key", chunk.key, chunk.query);
    validate_grad_like_tensor(chunk.grad_value, "Grad value", chunk.value, chunk.query);

    validate_sdpa_tensor(tensor_args.u_scaler, "U scaler", chunk.query, ttnn::DataType::FLOAT32);
    const auto [B, NH, S, E] = chunk.query.padded_shape().to_array_4D();
    const ttnn::Shape expected_u_scaler_shape{1, 1, B * NH * S, tt::constants::TILE_WIDTH};
    TT_FATAL(
        tensor_args.u_scaler.logical_shape() == expected_u_scaler_shape,
        "U scaler shape {} must be {} (one FP32 tile column per query row)",
        tensor_args.u_scaler.logical_shape(),
        expected_u_scaler_shape);
}

RingSDPABwKVDeviceOperation::spec_return_value_t RingSDPABwKVDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {
        .grad_key = tensor_args.chunk.grad_key.tensor_spec(), .grad_value = tensor_args.chunk.grad_value.tensor_spec()};
}

RingSDPABwKVDeviceOperation::tensor_return_value_t RingSDPABwKVDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {.grad_key = tensor_args.chunk.grad_key, .grad_value = tensor_args.chunk.grad_value};
}

std::vector<tt::tt_metal::TensorTopology> RingSDPABwKVDeviceOperation::compute_output_topologies(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {tensor_args.chunk.grad_key.tensor_topology(), tensor_args.chunk.grad_value.tensor_topology()};
}

}  // namespace ttml::metal::ops::ring_sdpa_bw::kv

namespace ttnn::prim {

ttml::metal::ops::ring_sdpa_bw::kv::RingSDPABwKVDeviceOperation::tensor_return_value_t ttml_ring_sdpa_bw_kv(
    ttml::metal::ops::ring_sdpa_bw::kv::RingSDPABwKVChunk chunk,
    const ttnn::Tensor& u_scaler,
    uint32_t ring_size,
    uint32_t ring_axis,
    uint32_t step,
    ttml::metal::AttentionMaskType mask_type,
    ttml::metal::ops::ring_sdpa_bw::RingDirection ring_direction,
    ttml::metal::ops::RingLoadBalancing load_balancing) {
    using OperationType = ttml::metal::ops::ring_sdpa_bw::kv::RingSDPABwKVDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        .ring_size = ring_size,
        .ring_axis = ring_axis,
        .step = step,
        .mask_type = mask_type,
        .ring_direction = ring_direction,
        .load_balancing = load_balancing};

    auto tensor_args = OperationType::tensor_args_t{.chunk = std::move(chunk), .u_scaler = u_scaler};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
