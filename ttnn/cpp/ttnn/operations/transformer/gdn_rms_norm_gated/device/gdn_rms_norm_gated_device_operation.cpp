// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gdn_rms_norm_gated_device_operation.hpp"

#include <cmath>

#include <tt-metalium/constants.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

GdnRmsNormGatedDeviceOperation::program_factory_t GdnRmsNormGatedDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return GdnRmsNormGatedProgramFactory{};
}

void GdnRmsNormGatedDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    using namespace tt::constants;
    auto check = [](const Tensor& t, const char* name, DataType dtype, uint32_t rank) {
        TT_FATAL(t.buffer() != nullptr, "gdn_rms_norm_gated: {} must be on device", name);
        TT_FATAL(t.layout() == Layout::TILE, "gdn_rms_norm_gated: {} must be TILE layout", name);
        TT_FATAL(t.dtype() == dtype, "gdn_rms_norm_gated: {} must be {}", name, dtype);
        TT_FATAL(!t.memory_config().is_sharded(), "gdn_rms_norm_gated: {} must be interleaved", name);
        TT_FATAL(t.logical_shape().rank() == rank, "gdn_rms_norm_gated: {} must have rank {}", name, rank);
    };
    check(in.o, "o", DataType::FLOAT32, 4);
    check(in.z, "z", DataType::BFLOAT16, 3);
    check(in.weight, "weight", DataType::FLOAT32, 3);

    const auto& os = in.o.logical_shape();
    const uint32_t B = os[0], H = os[2], V = os[3];
    TT_FATAL(os[1] == 1, "gdn_rms_norm_gated: o must be [B, 1, H, V], got {}", os);
    TT_FATAL(B <= TILE_HEIGHT, "gdn_rms_norm_gated: at most {} users (one tile row), got {}", TILE_HEIGHT, B);
    TT_FATAL(V % TILE_WIDTH == 0, "gdn_rms_norm_gated: V ({}) must be a multiple of {}", V, TILE_WIDTH);
    TT_FATAL(
        in.z.logical_shape() == ttnn::Shape({1, B, H * V}),
        "gdn_rms_norm_gated: z must be [1, B, H * V] = [1, {}, {}], got {}",
        B,
        H * V,
        in.z.logical_shape());
    TT_FATAL(
        in.weight.logical_shape() == ttnn::Shape({1, TILE_HEIGHT, V}),
        "gdn_rms_norm_gated: weight must be the norm weight in every row of a tile, [1, {}, V] = [1, {}, {}], got {}",
        TILE_HEIGHT,
        TILE_HEIGHT,
        V,
        in.weight.logical_shape());
    TT_FATAL(
        std::isfinite(attrs.eps) && attrs.eps > 0.0f,
        "gdn_rms_norm_gated: eps must be positive and finite, got {}",
        attrs.eps);
}

GdnRmsNormGatedDeviceOperation::spec_return_value_t GdnRmsNormGatedDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    // [1, B, H * V] like z, fp32 like the ttnn chain it replaces (rms_norm of the fp32 o, then the gate multiply)
    return TensorSpec(
        in.z.logical_shape(), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), attrs.output_mem_config));
}

GdnRmsNormGatedDeviceOperation::tensor_return_value_t GdnRmsNormGatedDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.o.device());
}

Tensor gdn_rms_norm_gated(
    const Tensor& o,
    const Tensor& z,
    const Tensor& weight,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = GdnRmsNormGatedDeviceOperation;
    auto attrs = OperationType::operation_attributes_t{.output_mem_config = output_mem_config, .eps = eps};
    auto tensor_args = OperationType::tensor_args_t{.o = o, .z = z, .weight = weight};
    return ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

}  // namespace ttnn::prim
