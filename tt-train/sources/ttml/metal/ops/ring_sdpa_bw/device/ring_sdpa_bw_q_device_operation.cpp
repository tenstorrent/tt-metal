// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_sdpa_bw_q_device_operation.hpp"

#include <fmt/core.h>

#include <tt-metalium/workload/legacy/host_api.hpp>

#include "metal/ops/common/ring_sdpa_utils.hpp"

namespace ttml::metal::ops::ring_sdpa_bw::q {

using namespace tt::tt_metal;
using namespace ttnn;

namespace {

tt::tt_metal::TensorSpec u_scaler_spec(const ttnn::Tensor& query) {
    const auto [B, NH, S, E] = query.padded_shape().to_array_4D();
    auto u_scaler_shape = ttnn::Shape({1, 1, B * NH * S, tt::constants::TILE_WIDTH});
    auto mem_config =
        tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM);
    return tt::tt_metal::TensorSpec(
        u_scaler_shape,
        tt::tt_metal::TensorLayout(tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::TILE, mem_config));
}

}  // namespace

void RingSDPABwQDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const auto& chunk = tensor_args.chunk;
    validate_ring_attributes(attrs, chunk.query);
    validate_ring_load_balancing(attrs, chunk.query);
    const bool allow_unequal_seq_len = no_device_runs_causal(attrs) && attrs.load_balancing == RingLoadBalancing::None;
    validate_ring_qkv(chunk.query, chunk.key, chunk.value, allow_unequal_seq_len);
    validate_output_like_tensor(chunk.grad_output, "Grad output", chunk.query, chunk.value);
    validate_output_like_tensor(chunk.attn_output, "Attention output", chunk.query, chunk.value);
    validate_intermediates_tensor(chunk.intermediates, chunk.query);
    validate_grad_like_tensor(chunk.grad_query, "Grad query", chunk.query, chunk.query);
}

RingSDPABwQDeviceOperation::spec_return_value_t RingSDPABwQDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {
        .grad_query = tensor_args.chunk.grad_query.tensor_spec(), .u_scaler = u_scaler_spec(tensor_args.chunk.query)};
}

RingSDPABwQDeviceOperation::tensor_return_value_t RingSDPABwQDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    const auto& query = tensor_args.chunk.query;
    return {
        .grad_query = tensor_args.chunk.grad_query,
        .u_scaler = ttnn::create_device_tensor(u_scaler_spec(query), query.device())};
}

std::vector<tt::tt_metal::TensorTopology> RingSDPABwQDeviceOperation::compute_output_topologies(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    return {tensor_args.chunk.grad_query.tensor_topology(), tensor_args.chunk.query.tensor_topology()};
}

}  // namespace ttml::metal::ops::ring_sdpa_bw::q

namespace ttnn::prim {

ttml::metal::ops::ring_sdpa_bw::q::RingSDPABwQDeviceOperation::tensor_return_value_t ttml_ring_sdpa_bw_q(
    ttml::metal::ops::ring_sdpa_bw::q::RingSDPABwQChunk chunk,
    uint32_t ring_size,
    uint32_t ring_axis,
    uint32_t step,
    ttml::metal::AttentionMaskType mask_type,
    ttml::metal::ops::ring_sdpa_bw::RingDirection ring_direction,
    ttml::metal::ops::RingLoadBalancing load_balancing) {
    using OperationType = ttml::metal::ops::ring_sdpa_bw::q::RingSDPABwQDeviceOperation;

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
