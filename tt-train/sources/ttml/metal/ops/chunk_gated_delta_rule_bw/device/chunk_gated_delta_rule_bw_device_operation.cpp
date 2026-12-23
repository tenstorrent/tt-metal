// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "chunk_gated_delta_rule_bw_device_operation.hpp"

#include <tuple>

#include "chunk_gated_delta_rule_bw_program_factory.hpp"
#include "metal/common/tensor_validation.hpp"
#include "metal/ops/chunk_gated_delta_rule_common/chunk_gated_delta_rule_shapes.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device {

namespace {

constexpr const char* kOp = "chunk_gated_delta_rule_bw";

// Every input is DRAM interleaved TILE (the kernels address DRAM through TensorAccessor); only the dtypes differ.
DeviceTensorRequirements dram_tile(std::vector<tt::tt_metal::DataType> dtypes) {
    return {.dtypes = std::move(dtypes), .buffer_type = tt::tt_metal::BufferType::DRAM};
}

}  // namespace

void ChunkGatedDeltaRuleBackwardDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const std::vector<tt::tt_metal::DataType> float_dtypes = {
        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::DataType::FLOAT32};
    check_device_tensor(tensor_args.q, kOp, "q", dram_tile(float_dtypes));
    // Every input but the gates and the initial state follows q's dtype.
    const auto dtype = tensor_args.q.dtype();
    const auto like_q = dram_tile({dtype});
    check_device_tensor(tensor_args.k, kOp, "k", like_q);
    check_device_tensor(tensor_args.v, kOp, "v", like_q);
    // The gates may be BF16 or FP32 whatever q's dtype is, matching the forward; beta must match g.
    const auto gate_dtype = tensor_args.g.dtype();
    check_device_tensor(tensor_args.g, kOp, "g", dram_tile(float_dtypes));
    check_device_tensor(tensor_args.beta, kOp, "beta", dram_tile({gate_dtype}));
    check_device_tensor(tensor_args.d_out, kOp, "d_out", like_q);
    // The state may be BF16 or FP32 whatever q's dtype is (the forward takes it in FP32); dh0 comes back in it.
    if (tensor_args.initial_state.has_value()) {
        check_device_tensor(*tensor_args.initial_state, kOp, "initial_state", dram_tile(float_dtypes));
    }
    if (tensor_args.d_final_state.has_value()) {
        check_device_tensor(*tensor_args.d_final_state, kOp, "d_final_state", like_q);
    }
    for (const auto& [tensor, name] :
         {std::pair{&tensor_args.k, "k"},
          std::pair{&tensor_args.v, "v"},
          std::pair{&tensor_args.g, "g"},
          std::pair{&tensor_args.beta, "beta"},
          std::pair{&tensor_args.d_out, "d_out"},
          std::pair{&tensor_args.h, "h"},
          std::pair{&tensor_args.v_new, "v_new"},
          std::pair{&tensor_args.a, "a"}}) {
        check_same_device(*tensor, tensor_args.q, kOp, name, "q");
    }
    for (const auto& [optional_tensor, name] :
         {std::pair{&tensor_args.initial_state, "initial_state"},
          std::pair{&tensor_args.d_final_state, "d_final_state"}}) {
        if (optional_tensor->has_value()) {
            check_same_device(**optional_tensor, tensor_args.q, kOp, name, "q");
        }
    }
    for (const auto& [tensor, name] :
         {std::pair{&tensor_args.q, "q"},
          std::pair{&tensor_args.k, "k"},
          std::pair{&tensor_args.v, "v"},
          std::pair{&tensor_args.g, "g"},
          std::pair{&tensor_args.beta, "beta"},
          std::pair{&tensor_args.d_out, "d_out"}}) {
        check_default_tile(*tensor, kOp, name);
        check_tile_padding(*tensor, kOp, name);
    }
    for (const auto& [optional_tensor, name] :
         {std::pair{&tensor_args.initial_state, "initial_state"},
          std::pair{&tensor_args.d_final_state, "d_final_state"}}) {
        if (optional_tensor->has_value()) {
            check_default_tile(**optional_tensor, kOp, name);
            check_tile_padding(**optional_tensor, kOp, name);
        }
    }

    namespace common = chunk_gated_delta_rule_common;
    const auto dims = common::check_input_shapes(
        kOp,
        tensor_args.q.logical_shape(),
        tensor_args.k.logical_shape(),
        tensor_args.v.logical_shape(),
        tensor_args.g.logical_shape(),
        tensor_args.beta.logical_shape(),
        args.key_head_dim,
        args.chunk_size);
    check_limits(*tensor_args.q.device(), dims.HV, dims.K, dims.C, dtype, gate_dtype);
    const uint32_t BH = dims.B * dims.HV;
    const auto& d_out_shape = tensor_args.d_out.logical_shape();
    TT_FATAL(
        d_out_shape == tensor_args.v.logical_shape() || d_out_shape == ttnn::Shape({BH, 1U, dims.T, dims.V}),
        "{}: d_out must be token-major {} or head-major [{}, 1, {}, {}], got {}",
        kOp,
        tensor_args.v.logical_shape(),
        BH,
        dims.T,
        dims.V,
        d_out_shape);
    for (const auto& [state, name] :
         {std::pair{&tensor_args.initial_state, "initial_state"},
          std::pair{&tensor_args.d_final_state, "d_final_state"}}) {
        if (state->has_value()) {
            common::check_state_shape(kOp, name, dims, (*state)->logical_shape());
        }
    }

    // The saved forward: T_inv (a), the states entering each chunk (h) and the corrected values (v_new).
    const ttnn::Shape h_shape({BH, dims.T / dims.C, dims.K, dims.V});
    const ttnn::Shape v_new_shape({BH, 1U, dims.T, dims.V});
    const ttnn::Shape a_shape({BH, 1U, dims.T, dims.C});
    for (const auto& [tensor, name, shape] :
         {std::tuple{&tensor_args.h, "h", &h_shape},
          std::tuple{&tensor_args.v_new, "v_new", &v_new_shape},
          std::tuple{&tensor_args.a, "a", &a_shape}}) {
        check_device_tensor(*tensor, kOp, name, dram_tile({tt::tt_metal::DataType::FLOAT32}));
        check_default_tile(*tensor, kOp, name);
        check_shape(*tensor, kOp, name, *shape);
    }
}

spec_return_value_t ChunkGatedDeltaRuleBackwardDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const Geometry geo = make_geometry(args, tensor_args);
    const auto dtype = tensor_args.q.dtype();
    const auto layout = [](tt::tt_metal::DataType dt) {
        return tt::tt_metal::TensorLayout(dt, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG);
    };

    spec_return_value_t specs;
    // dq/dk: one [B,1,T,HK*K] plane per value head of a key head; the caller sums the G planes, in FLOAT32 when
    // G > 1 so the sum is rounded to q's dtype once.
    const ttnn::Shape dqk_shape({geo.G * geo.B, 1U, geo.T, geo.HK * geo.K});
    const auto dqk_dtype = geo.dqk_f32() ? tt::tt_metal::DataType::FLOAT32 : dtype;
    specs.emplace_back(dqk_shape, layout(dqk_dtype));
    specs.emplace_back(dqk_shape, layout(dqk_dtype));
    specs.emplace_back(tensor_args.v.logical_shape(), layout(dtype));
    // dg and dbeta come back in the gates' dtype and dh0 in the state's: the fp32 accumulators are rounded once,
    // to the dtype the caller keeps them in.
    specs.emplace_back(tensor_args.g.logical_shape(), layout(tensor_args.g.dtype()));
    specs.emplace_back(tensor_args.g.logical_shape(), layout(tensor_args.g.dtype()));
    specs.emplace_back(
        ttnn::Shape({1U, 1U, geo.scratch_tiles * tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH}),
        layout(tt::tt_metal::DataType::FLOAT32));
    if (tensor_args.initial_state.has_value()) {
        specs.emplace_back(ttnn::Shape({geo.B, geo.HV, geo.K, geo.V}), layout(tensor_args.initial_state->dtype()));
    }
    return specs;
}

tensor_return_value_t ChunkGatedDeltaRuleBackwardDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    tensor_return_value_t outputs;
    auto* device = tensor_args.q.device();
    for (const auto& spec : compute_output_specs(args, tensor_args)) {
        outputs.push_back(ttnn::create_device_tensor(spec, device));
    }
    return outputs;
}

ttsl::hash::hash_t ChunkGatedDeltaRuleBackwardDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // scale is a runtime arg that override_runtime_arguments() rewrites on every hit.
    operation_attributes_t keyed_args = args;
    keyed_args.scale = 0.0F;
    return tt::tt_metal::operation::hash_operation<ChunkGatedDeltaRuleBackwardDeviceOperation>(keyed_args, tensor_args);
}

}  // namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device

namespace ttnn::prim {

ttml::metal::ops::chunk_gated_delta_rule_bw::device::ChunkGatedDeltaRuleBackwardDeviceOperation::tensor_return_value_t
ttml_chunk_gated_delta_rule_bw(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& g,
    const ttnn::Tensor& beta,
    const ttnn::Tensor& d_out,
    const ttnn::Tensor& h,
    const ttnn::Tensor& v_new,
    const ttnn::Tensor& a,
    const std::optional<ttnn::Tensor>& initial_state,
    const std::optional<ttnn::Tensor>& d_final_state,
    uint32_t chunk_size,
    uint32_t key_head_dim,
    float scale) {
    using OperationType =
        ttml::metal::ops::chunk_gated_delta_rule_bw::device::ChunkGatedDeltaRuleBackwardDeviceOperation;
    auto attributes =
        OperationType::operation_attributes_t{.chunk_size = chunk_size, .key_head_dim = key_head_dim, .scale = scale};
    auto tensor_args = OperationType::tensor_args_t{
        .q = q,
        .k = k,
        .v = v,
        .g = g,
        .beta = beta,
        .d_out = d_out,
        .h = h,
        .v_new = v_new,
        .a = a,
        .initial_state = initial_state,
        .d_final_state = d_final_state};
    return ttnn::device_operation::launch<OperationType>(attributes, tensor_args);
}

}  // namespace ttnn::prim
