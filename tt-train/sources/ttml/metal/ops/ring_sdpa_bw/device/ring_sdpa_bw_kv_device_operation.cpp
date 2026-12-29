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
    validate_ring_attributes(attrs, tensor_args.query);
    validate_ring_load_balancing(attrs, tensor_args.query);
    validate_ring_qkv(tensor_args.query, tensor_args.key, tensor_args.value);
    validate_output_like_tensor(tensor_args.grad_output, "Grad output", tensor_args.query, tensor_args.value);
    validate_intermediates_tensor(tensor_args.intermediates, tensor_args.query);
    validate_grad_like_tensor(tensor_args.grad_key, "Grad key", tensor_args.key, tensor_args.query);
    validate_grad_like_tensor(tensor_args.grad_value, "Grad value", tensor_args.value, tensor_args.query);

    validate_sdpa_tensor(tensor_args.u_scaler, "U scaler", tensor_args.query, ttnn::DataType::FLOAT32);
    const auto [B, NH, S, E] = tensor_args.query.padded_shape().to_array_4D();
    const ttnn::Shape expected_u_scaler_shape{1, 1, B * NH * S, tt::constants::TILE_WIDTH};
    TT_FATAL(
        tensor_args.u_scaler.logical_shape() == expected_u_scaler_shape,
        "U scaler shape {} must be {} (one FP32 tile column per query row)",
        tensor_args.u_scaler.logical_shape(),
        expected_u_scaler_shape);
}

RingSDPABwKVDeviceOperation::spec_return_value_t RingSDPABwKVDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {.grad_key = tensor_args.grad_key.tensor_spec(), .grad_value = tensor_args.grad_value.tensor_spec()};
}

RingSDPABwKVDeviceOperation::tensor_return_value_t RingSDPABwKVDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {.grad_key = tensor_args.grad_key, .grad_value = tensor_args.grad_value};
}

std::vector<tt::tt_metal::TensorTopology> RingSDPABwKVDeviceOperation::compute_output_topologies(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {tensor_args.grad_key.tensor_topology(), tensor_args.grad_value.tensor_topology()};
}

}  // namespace ttml::metal::ops::ring_sdpa_bw::kv

namespace ttnn::prim {

ttml::metal::ops::ring_sdpa_bw::kv::RingSDPABwKVDeviceOperation::tensor_return_value_t ttml_ring_sdpa_bw_kv(
    ttml::metal::ops::ring_sdpa_bw::kv::RingSDPABwKVInputs tensor_args,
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

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
