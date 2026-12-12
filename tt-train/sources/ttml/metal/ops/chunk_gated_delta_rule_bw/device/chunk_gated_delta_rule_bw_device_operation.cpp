// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "chunk_gated_delta_rule_bw_device_operation.hpp"

#include <enchantum/enchantum.hpp>
#include <tuple>

#include "chunk_gated_delta_rule_bw_program_factory.hpp"
#include "metal/common/tensor_validation.hpp"
#include "metal/ops/chunk_gated_delta_rule_bw/chunk_gated_delta_rule_bw.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device {

namespace {

constexpr const char* kOp = "chunk_gated_delta_rule_bw";

// Every input is DRAM interleaved TILE (the kernels address DRAM through TensorAccessor); only the dtypes differ.
DeviceTensorRequirements dram_tile(std::vector<tt::tt_metal::DataType> dtypes) {
    return {.dtypes = std::move(dtypes), .buffer_type = tt::tt_metal::BufferType::DRAM};
}

// Shape, dtype and placement of an input.  TensorAccessorArgs bake the buffer placement into the
// compile-time args, so the program key has to contain everything they depend on instead of leaning on
// validation (which runs on cache hits too, today, and pins DRAM interleaved) to keep them equal.
auto describe(const ttnn::Tensor& tensor) {
    return std::make_tuple(tensor.logical_shape(), tensor.dtype(), tensor.memory_config());
}

auto describe(const std::optional<ttnn::Tensor>& tensor) {
    using Description = decltype(describe(*tensor));
    return tensor.has_value() ? std::optional<Description>(describe(*tensor)) : std::nullopt;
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

    const auto& q_shape = tensor_args.q.logical_shape();
    const auto qs = as_rank4(q_shape);
    const auto vs = as_rank4(tensor_args.v.logical_shape());
    const auto gs = as_rank4(tensor_args.g.logical_shape());
    const auto ds = as_rank4(tensor_args.d_out.logical_shape());
    TT_FATAL(
        qs.rank() == 4 && vs.rank() == 4 && gs.rank() == 4 && ds.rank() == 4 && qs[1] == 1 && vs[1] == 1 &&
            gs[1] == 1 && ds[1] == 1,
        "chunk_gated_delta_rule_bw: q/k must be [B,T,HK*K], v [B,T,HV*V], g/beta [B,T,HV] (or [B,1,T,X]), d_out "
        "[B,T,HV*V] or [B*HV,1,T,V]; got q={} v={} g={} d_out={}",
        q_shape,
        tensor_args.v.logical_shape(),
        tensor_args.g.logical_shape(),
        tensor_args.d_out.logical_shape());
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
    const uint32_t B = qs[0];
    const uint32_t T = qs[2];
    const uint32_t HV = gs[3];
    TT_FATAL(
        tensor_args.k.logical_shape() == q_shape && tensor_args.beta.logical_shape() == tensor_args.g.logical_shape() &&
            vs[0] == B && vs[2] == T && gs[0] == B && gs[2] == T,
        "chunk_gated_delta_rule_bw: shapes disagree: q={} k={} v={} g={} beta={}",
        q_shape,
        tensor_args.k.logical_shape(),
        tensor_args.v.logical_shape(),
        tensor_args.g.logical_shape(),
        tensor_args.beta.logical_shape());
    TT_FATAL(
        HV >= 1 && HV <= kChunkGatedDeltaRuleBwMaxValueHeads,
        "chunk_gated_delta_rule_bw: HV={} must be in [1, {}]",
        HV,
        kChunkGatedDeltaRuleBwMaxValueHeads);

    const uint32_t C = args.chunk_size;
    TT_FATAL(C == 32U || C == 64U, "chunk_gated_delta_rule_bw: chunk_size must be 32 or 64, got {}", C);
    TT_FATAL(
        T % C == 0U,
        "chunk_gated_delta_rule_bw: T={} must be a multiple of chunk_size={} (whole token tiles move as pages)",
        T,
        C);
    TT_FATAL(
        B >= 1U && T >= C,
        "chunk_gated_delta_rule_bw: B={} must be at least 1 and T={} at least chunk_size={}",
        B,
        T,
        C);

    // A page is [32 tokens x 32 dims] of one head; a head dim off the tile grid would address pages
    // straddling two heads.
    const uint32_t K = args.key_head_dim;
    TT_FATAL(vs[3] % HV == 0U, "chunk_gated_delta_rule_bw: v width {} is not a multiple of HV={}", vs[3], HV);
    const uint32_t V = vs[3] / HV;
    TT_FATAL(
        K > 0U && K % tt::constants::TILE_WIDTH == 0U && V % tt::constants::TILE_WIDTH == 0U,
        "chunk_gated_delta_rule_bw: K={} and V={} must be multiples of 32",
        K,
        V);
    TT_FATAL(qs[3] % K == 0U, "chunk_gated_delta_rule_bw: q width {} is not a multiple of K={}", qs[3], K);
    const uint32_t HK = qs[3] / K;
    TT_FATAL(
        HK >= 1U && HV % HK == 0U,
        "chunk_gated_delta_rule_bw: value heads HV={} must be a multiple of key heads HK={}",
        HV,
        HK);
    TT_FATAL(
        ds == vs || ds == ttnn::Shape({B * HV, 1U, T, V}),
        "chunk_gated_delta_rule_bw: d_out must be token-major {} or head-major [{}, 1, {}, {}], got {}",
        vs,
        B * HV,
        T,
        V,
        tensor_args.d_out.logical_shape());

    const ttnn::Shape state_shape({B, HV, K, V});
    for (const auto& [state, name] :
         {std::pair{&tensor_args.initial_state, "initial_state"},
          std::pair{&tensor_args.d_final_state, "d_final_state"}}) {
        if (state->has_value()) {
            TT_FATAL(
                (*state)->logical_shape() == state_shape,
                "chunk_gated_delta_rule_bw: {} must be {}, got {}",
                name,
                state_shape,
                (*state)->logical_shape());
        }
    }

    // The saved forward: T_inv (a), the states entering each chunk (h) and the corrected values (v_new).
    const uint32_t BH = B * HV;
    const ttnn::Shape h_shape({BH, T / C, K, V});
    const ttnn::Shape v_new_shape({BH, 1U, T, V});
    const ttnn::Shape a_shape({BH, 1U, T, C});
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
    const auto layout = [&](tt::tt_metal::DataType dt, const tt::tt_metal::MemoryConfig& mem) {
        return tt::tt_metal::TensorLayout(dt, tt::tt_metal::Layout::TILE, mem);
    };
    const auto& out_mem = args.output_memory_config;

    spec_return_value_t specs;
    // dq/dk: one [B,1,T,HK*K] plane per value head of a key head; the caller sums the G planes, in FLOAT32 when
    // G > 1 so the sum is rounded to q's dtype once.
    const ttnn::Shape dqk_shape({geo.G * geo.B, 1U, geo.T, geo.HK * geo.K});
    const auto dqk_dtype = geo.dqk_f32() ? tt::tt_metal::DataType::FLOAT32 : dtype;
    specs.emplace_back(dqk_shape, layout(dqk_dtype, out_mem));
    specs.emplace_back(dqk_shape, layout(dqk_dtype, out_mem));
    specs.emplace_back(tensor_args.v.logical_shape(), layout(dtype, out_mem));
    // dg and dbeta come back in the gates' dtype and dh0 in the state's: the fp32 accumulators are rounded once,
    // to the dtype the caller keeps them in.
    specs.emplace_back(tensor_args.g.logical_shape(), layout(tensor_args.g.dtype(), out_mem));
    specs.emplace_back(tensor_args.g.logical_shape(), layout(tensor_args.g.dtype(), out_mem));
    specs.emplace_back(
        ttnn::Shape({1U, 1U, geo.scratch_tiles * tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH}),
        layout(tt::tt_metal::DataType::FLOAT32, ttnn::DRAM_MEMORY_CONFIG));
    if (tensor_args.initial_state.has_value()) {
        specs.emplace_back(
            ttnn::Shape({geo.B, geo.HV, geo.K, geo.V}), layout(tensor_args.initial_state->dtype(), out_mem));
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
    return tt::tt_metal::operation::hash_operation<ChunkGatedDeltaRuleBackwardDeviceOperation>(
        args.chunk_size,
        args.key_head_dim,
        args.compute_kernel_config,
        args.output_memory_config,
        describe(tensor_args.q),
        describe(tensor_args.k),
        describe(tensor_args.v),
        describe(tensor_args.g),
        describe(tensor_args.beta),
        describe(tensor_args.d_out),
        describe(tensor_args.h),
        describe(tensor_args.v_new),
        describe(tensor_args.a),
        describe(tensor_args.initial_state),
        describe(tensor_args.d_final_state));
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
    float scale,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
    const tt::tt_metal::MemoryConfig& output_memory_config) {
    using OperationType =
        ttml::metal::ops::chunk_gated_delta_rule_bw::device::ChunkGatedDeltaRuleBackwardDeviceOperation;
    auto attributes = OperationType::operation_attributes_t{
        .chunk_size = chunk_size,
        .key_head_dim = key_head_dim,
        .scale = scale,
        .compute_kernel_config = compute_kernel_config,
        .output_memory_config = output_memory_config};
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
