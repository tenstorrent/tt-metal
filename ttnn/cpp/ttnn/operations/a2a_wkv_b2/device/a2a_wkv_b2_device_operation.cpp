// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "a2a_wkv_b2_device_operation.hpp"

#include <array>
#include <string_view>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>

#include "a2a_wkv_b2_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::a2a_wkv_b2 {

using namespace tt::tt_metal;

namespace {

constexpr std::array<uint32_t, 4> kAttnShape = {1, 96, 160, 512};  // per chip: [1, H, T, L]
constexpr std::array<uint32_t, 4> kWShape = {1, 96, 512, 128};     // per chip: [1, H, L, V]

bool shape_is(const ttnn::Shape& shape, const std::array<uint32_t, 4>& want) {
    if (shape.rank() != want.size()) {
        return false;
    }
    for (size_t i = 0; i < want.size(); ++i) {
        if (shape[static_cast<int32_t>(i)] != want[i]) {
            return false;
        }
    }
    return true;
}

bool is_dram_interleaved(const Tensor& t) {
    const auto& mc = t.memory_config();
    return mc.buffer_type() == BufferType::DRAM && mc.memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

// The value is formatted only on a refusal: the public entry runs this on every call.
void refuse_axis(bool supported, std::string_view axis, const auto& value, std::string_view allowed) {
    if (!supported) {
        throw UnsupportedAxisValue(fmt::format("a2a_wkv_b2: {}={} not in SUPPORTED [{}]", axis, value, allowed));
    }
}

void check_shape_contract(const Tensor& input, const Tensor& weight, int32_t cluster_axis) {
    const auto& attn_shape = input.logical_shape();
    const auto& w_shape = weight.logical_shape();
    if (!shape_is(attn_shape, kAttnShape)) {
        throw std::invalid_argument(
            fmt::format("a2a_wkv_b2: attn must be [1, 96, 160, 512] per chip, got {}", attn_shape));
    }
    if (!shape_is(w_shape, kWShape)) {
        throw std::invalid_argument(
            fmt::format("a2a_wkv_b2: W must be [1, 96, 512, 128] per chip (all heads), got {}", w_shape));
    }
    const uint32_t H = attn_shape[1];
    const uint32_t T = attn_shape[2];
    if (w_shape[1] != H || w_shape[2] != attn_shape[3]) {
        throw std::invalid_argument(fmt::format("a2a_wkv_b2: W {} does not match attn {}", w_shape, attn_shape));
    }
    if (T % tt::constants::TILE_HEIGHT != 0) {
        throw std::invalid_argument(
            fmt::format("a2a_wkv_b2: tokens per chip ({}) must be a multiple of {}", T, tt::constants::TILE_HEIGHT));
    }
    const auto& mesh_shape = input.device()->shape();
    if (cluster_axis < 0 || static_cast<size_t>(cluster_axis) >= mesh_shape.dims()) {
        throw std::invalid_argument(
            fmt::format("a2a_wkv_b2: cluster_axis={} out of range for mesh {}", cluster_axis, mesh_shape));
    }
    const uint32_t n = mesh_shape[cluster_axis];
    if (n != detail::kRingSize) {
        throw std::invalid_argument(
            fmt::format("a2a_wkv_b2: mesh axis {} must be {} chips long, got {}", cluster_axis, detail::kRingSize, n));
    }
    if (H % n != 0) {
        throw std::invalid_argument(fmt::format("a2a_wkv_b2: heads ({}) must divide by the ring size ({})", H, n));
    }
    if (!is_dram_interleaved(input)) {
        throw std::invalid_argument("a2a_wkv_b2: attn must be DRAM interleaved");
    }
    if (!is_dram_interleaved(weight)) {
        throw std::invalid_argument("a2a_wkv_b2: W must be DRAM interleaved");
    }
    if (weight.layout() != Layout::TILE) {
        throw std::invalid_argument("a2a_wkv_b2: W must be TILE_LAYOUT");
    }
}

}  // namespace

ComputeConfigDescriptor default_compute_kernel_config() {
    ComputeConfigDescriptor config;
    config.math_fidelity = MathFidelity::HiFi2;
    config.fp32_dest_acc_en = false;
    config.math_approx_mode = false;
    return config;
}

void check_support(const A2aWkvB2Params& attrs, const A2aWkvB2Inputs& t) {
    refuse_axis(t.input_tensor.dtype() == DataType::BFLOAT16, "dtype", t.input_tensor.dtype(), "BFLOAT16");
    refuse_axis(t.input_tensor.layout() == Layout::ROW_MAJOR, "layout", t.input_tensor.layout(), "ROW_MAJOR");
    refuse_axis(t.weight.dtype() == DataType::BFLOAT8_B, "weight_dtype", t.weight.dtype(), "BFLOAT8_B");
    refuse_axis(
        !attrs.compute_config.fp32_dest_acc_en,
        "fp32_dest_acc_en",
        attrs.compute_config.fp32_dest_acc_en ? "True" : "False",
        "False");

    check_shape_contract(t.input_tensor, t.weight, attrs.cluster_axis);

    const uint32_t n = t.input_tensor.device()->shape()[attrs.cluster_axis];
    // Streams per direction = distinct hop counts in one direction (the antipode split adds one per side).
    const uint32_t streams_per_direction = ((n - 1) / 2) + (n % 2 == 0 ? 1 : 0);
    if (attrs.num_links != static_cast<int32_t>(streams_per_direction)) {
        throw NumLinksNotImplemented(fmt::format(
            "a2a_wkv_b2: num_links={} unsupported; Phase 0 needs num_links == {}",
            attrs.num_links,
            streams_per_direction));
    }
}

A2aWkvB2DeviceOperation::program_factory_t A2aWkvB2DeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return A2aWkvB2MeshWorkloadFactory{};
}

void A2aWkvB2DeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    check_support(attrs, tensor_args);
}

void A2aWkvB2DeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {}

A2aWkvB2DeviceOperation::spec_return_value_t A2aWkvB2DeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const auto& attn_shape = tensor_args.input_tensor.logical_shape();
    const uint32_t n = tensor_args.input_tensor.device()->shape()[attrs.cluster_axis];
    const uint32_t V = tensor_args.weight.logical_shape()[-1];
    return TensorSpec(
        ttnn::Shape({1, attn_shape[1] / n, attn_shape[2] * n, V}),
        TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), ttnn::L1_MEMORY_CONFIG));
}

A2aWkvB2DeviceOperation::tensor_return_value_t A2aWkvB2DeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.input_tensor.device());
}

}  // namespace ttnn::operations::a2a_wkv_b2

namespace ttnn::prim {

Tensor a2a_wkv_b2(
    const Tensor& input_tensor, const Tensor& weight, const ttnn::operations::a2a_wkv_b2::A2aWkvB2Params& params) {
    using OperationType = ttnn::operations::a2a_wkv_b2::A2aWkvB2DeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.input_tensor = input_tensor, .weight = weight});
}

}  // namespace ttnn::prim
