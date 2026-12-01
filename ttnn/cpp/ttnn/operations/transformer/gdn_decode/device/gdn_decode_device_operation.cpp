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
    if (!attrs.raw_gates) {
        check(in.beta, "beta", 3);
        check(in.g, "g", 3);
    }
    check(in.state, "state", 4);

    const auto& ss = in.state.logical_shape();
    const uint32_t B = ss[0], H = ss[1], K = ss[2], V = ss[3];
    if (attrs.fused_qkv) {
        const Tensor& qkv = in.q;
        TT_FATAL(qkv.buffer() != nullptr, "gdn_decode: qkv must be on device");
        TT_FATAL(qkv.layout() == Layout::TILE, "gdn_decode: qkv must be TILE layout");
        TT_FATAL(qkv.dtype() == DataType::BFLOAT16, "gdn_decode: qkv must be BFLOAT16");
        TT_FATAL(!qkv.memory_config().is_sharded(), "gdn_decode: qkv must be interleaved");
        const auto& xs = qkv.logical_shape();
        TT_FATAL(
            xs.rank() == 3 && xs[0] == 1 && xs[1] == B, "gdn_decode: qkv must be [1, B, C], B = {}, got {}", B, xs);
        TT_FATAL(B <= TILE_HEIGHT, "gdn_decode: qkv holds at most {} users (one tile row), got {}", TILE_HEIGHT, B);
        const uint32_t C = xs[2];
        TT_FATAL(
            C > H * V && (C - H * V) % (2 * K) == 0,
            "gdn_decode: qkv width {} must be 2 * Nk * {} + {} * {}",
            C,
            K,
            H,
            V);
        const uint32_t Nk = (C - H * V) / (2 * K);
        TT_FATAL(H % Nk == 0, "gdn_decode: {} value heads must be a multiple of the {} key heads", H, Nk);
    } else {
        check(in.q, "q", 4);
        check(in.k, "k", 4);
        check(in.v, "v", 4);
        const auto& qs = in.q.logical_shape();
        const auto& vs = in.v.logical_shape();
        TT_FATAL(qs == ttnn::Shape({B, 1, H, K}), "gdn_decode: q must be [B, 1, H, K], got {}", qs);
        TT_FATAL(in.k.logical_shape() == qs, "gdn_decode: k shape {} must match q {}", in.k.logical_shape(), qs);
        TT_FATAL(vs == ttnn::Shape({B, 1, H, V}), "gdn_decode: v must be [B, 1, H, V], got {}", vs);
    }
    if (attrs.raw_gates) {
        // b and a straight from the input projection, user b in row b; dt_bias and -exp(A_log) per head
        TT_FATAL(attrs.fused_qkv, "gdn_decode: raw beta and g (dt_bias, neg_exp_A) only with gdn_decode_qkv");
        TT_FATAL(
            in.dt_bias.has_value() && in.neg_exp_A.has_value(), "gdn_decode: raw gates need dt_bias and neg_exp_A");
        for (const auto& [t, name] : {std::pair{&in.beta, "b"}, std::pair{&in.g, "a"}}) {
            TT_FATAL(t->buffer() != nullptr, "gdn_decode: {} must be on device", name);
            TT_FATAL(t->layout() == Layout::TILE, "gdn_decode: {} must be TILE layout", name);
            TT_FATAL(t->dtype() == DataType::BFLOAT16, "gdn_decode: {} must be BFLOAT16", name);
            TT_FATAL(!t->memory_config().is_sharded(), "gdn_decode: {} must be interleaved", name);
            TT_FATAL(
                t->logical_shape() == ttnn::Shape({1, B, H}),
                "gdn_decode: {} must be [1, B, H], got {}",
                name,
                t->logical_shape());
        }
        check(*in.dt_bias, "dt_bias", 3);
        check(*in.neg_exp_A, "neg_exp_A", 3);
        TT_FATAL(
            in.dt_bias->logical_shape() == ttnn::Shape({1, 1, H}),
            "gdn_decode: dt_bias must be [1, 1, H], got {}",
            in.dt_bias->logical_shape());
        TT_FATAL(
            in.neg_exp_A->logical_shape() == ttnn::Shape({1, 1, H}),
            "gdn_decode: neg_exp_A must be [1, 1, H], got {}",
            in.neg_exp_A->logical_shape());
    } else {
        TT_FATAL(
            in.beta.logical_shape() == ttnn::Shape({B, 1, H}),
            "gdn_decode: beta must be [B, 1, H], got {}",
            in.beta.logical_shape());
        TT_FATAL(
            in.g.logical_shape() == ttnn::Shape({B, 1, H}),
            "gdn_decode: g must be [B, 1, H], got {}",
            in.g.logical_shape());
    }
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
    // o [B, 1, H, V], from the state [B, H, K, V] (with fused_qkv there is no v of that shape)
    const auto& ss = in.state.logical_shape();
    return TensorSpec(
        ttnn::Shape({ss[0], 1, ss[1], ss[3]}),
        TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), attrs.output_mem_config));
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

Tensor gdn_decode_qkv(
    const Tensor& qkv,
    const Tensor& beta,
    const Tensor& g,
    const Tensor& state,
    float scale,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& mask,
    const std::optional<Tensor>& dt_bias,
    const std::optional<Tensor>& neg_exp_A) {
    using OperationType = GdnDecodeDeviceOperation;
    auto attrs = OperationType::operation_attributes_t{
        .output_mem_config = output_mem_config,
        .scale = scale,
        .eps = eps,
        .fused_qkv = true,
        .raw_gates = dt_bias.has_value() || neg_exp_A.has_value()};
    // q, k and v are all qkv: the reader takes each head's channels from it
    auto tensor_args = OperationType::tensor_args_t{
        .q = qkv,
        .k = qkv,
        .v = qkv,
        .beta = beta,
        .g = g,
        .state = state,
        .mask = mask,
        .dt_bias = dt_bias,
        .neg_exp_A = neg_exp_A};
    return ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

}  // namespace ttnn::prim
