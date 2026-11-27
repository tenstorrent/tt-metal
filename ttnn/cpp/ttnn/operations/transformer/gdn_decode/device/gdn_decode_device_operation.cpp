// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gdn_decode_device_operation.hpp"

#include <cmath>

#include <tt-metalium/constants.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

GdnDecodeDeviceOperation::program_factory_t GdnDecodeDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return GdnDecodeProgramFactory{};
}

void GdnDecodeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    using namespace tt::constants;
    auto check = [](const Tensor& t, const char* name, uint32_t rank) {
        TT_FATAL(t.buffer() != nullptr, "gdn_decode: {} must be on device", name);
        TT_FATAL(t.layout() == Layout::TILE, "gdn_decode: {} must be TILE layout", name);
        TT_FATAL(t.dtype() == DataType::FLOAT32, "gdn_decode: {} must be FLOAT32", name);
        TT_FATAL(!t.memory_config().is_sharded(), "gdn_decode: {} must be interleaved", name);
        TT_FATAL(t.logical_shape().rank() == rank, "gdn_decode: {} must have rank {}", name, rank);
    };
    check(in.q, "q", 4);
    check(in.k, "k", 4);
    check(in.v, "v", 4);
    check(in.beta, "beta", 3);
    check(in.g, "g", 3);
    check(in.state, "state", 4);

    const auto& qs = in.q.logical_shape();
    const auto& vs = in.v.logical_shape();
    const auto& ss = in.state.logical_shape();
    const uint32_t B = qs[0], H = qs[2], K = qs[3], V = vs[3];
    TT_FATAL(qs[1] == 1, "gdn_decode: q must be [B, 1, H, K], got {}", qs);
    TT_FATAL(in.k.logical_shape() == qs, "gdn_decode: k shape {} must match q {}", in.k.logical_shape(), qs);
    TT_FATAL(vs[0] == B && vs[1] == 1 && vs[2] == H, "gdn_decode: v must be [B, 1, H, V], got {}", vs);
    TT_FATAL(
        in.beta.logical_shape() == ttnn::Shape({B, 1, H}), "gdn_decode: beta must be [B, 1, H], got {}",
        in.beta.logical_shape());
    TT_FATAL(in.g.logical_shape() == ttnn::Shape({B, 1, H}), "gdn_decode: g must be [B, 1, H], got {}", in.g.logical_shape());
    TT_FATAL(ss == ttnn::Shape({B, H, K, V}), "gdn_decode: state must be [B, H, K, V] = [{}, {}, {}, {}], got {}", B, H, K, V, ss);
    if (in.mask.has_value()) {
        check(*in.mask, "mask", 3);
        TT_FATAL(
            in.mask->logical_shape() == ttnn::Shape({B, 1, 1}),
            "gdn_decode: mask must be [B, 1, 1], got {}",
            in.mask->logical_shape());
    }
    TT_FATAL(K % TILE_WIDTH == 0 && V % TILE_WIDTH == 0, "gdn_decode: K ({}) and V ({}) must be multiples of 32", K, V);
    TT_FATAL(
        std::isfinite(attrs.scale) && attrs.scale > 0.0f, "gdn_decode: scale must be positive and finite, got {}",
        attrs.scale);
    TT_FATAL(
        std::isfinite(attrs.eps) && attrs.eps > 0.0f, "gdn_decode: eps must be positive and finite, got {}", attrs.eps);
}

GdnDecodeDeviceOperation::spec_return_value_t GdnDecodeDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return TensorSpec(
        in.v.logical_shape(), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), attrs.output_mem_config));
}

GdnDecodeDeviceOperation::tensor_return_value_t GdnDecodeDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.q.device());
}

Tensor gdn_decode(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& beta,
    const Tensor& g,
    const Tensor& state,
    float scale,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& mask) {
    using OperationType = GdnDecodeDeviceOperation;
    auto attrs =
        OperationType::operation_attributes_t{.output_mem_config = output_mem_config, .scale = scale, .eps = eps};
    auto tensor_args =
        OperationType::tensor_args_t{.q = q, .k = k, .v = v, .beta = beta, .g = g, .state = state, .mask = mask};
    return ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

}  // namespace ttnn::prim
