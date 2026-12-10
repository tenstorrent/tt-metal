// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_group_norm_device_operation.hpp"

#include <array>
#include <stdexcept>

#include <fmt/format.h>

#include <tt-metalium/tile.hpp>

#include "aten_group_norm_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_group_norm {

using namespace tt::tt_metal;

namespace {

bool is_supported_dtype(DataType dtype) { return dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32; }

// Two tensors on one device whose buffers overlap (a view of the same buffer included).
bool overlaps(const Tensor& a, const Tensor& b) {
    if (a.device() != b.device() || a.buffer()->buffer_type() != b.buffer()->buffer_type()) {
        return false;
    }
    const uint64_t a_begin = a.buffer()->address();  // smuggled-rta-ok: aliasing check, not a kernel argument
    const uint64_t b_begin = b.buffer()->address();  // smuggled-rta-ok: aliasing check, not a kernel argument
    return a_begin < b_begin + b.buffer()->aligned_size_per_bank() &&
           b_begin < a_begin + a.buffer()->aligned_size_per_bank();
}

constexpr std::array<const char*, output_index::COUNT> kOutputNames{"out", "mean", "rstd"};

}  // namespace

void check_support(const AtenGroupNormParams& attrs, const AtenGroupNormInputs& t) {
    const Tensor& x = t.input;
    for (const auto& [name, p] :
         {std::pair<const char*, const std::optional<Tensor>&>{"weight", t.weight},
          std::pair<const char*, const std::optional<Tensor>&>{"bias", t.bias}}) {
        if (p.has_value() && p->dtype() != x.dtype()) {
            throw UnsupportedAxisValue(fmt::format(
                "aten_group_norm: {} dtype {} differs from x's {} (mixed precision is not supported)",
                name,
                p->dtype(),
                x.dtype()));
        }
    }
    if (!is_supported_dtype(x.dtype())) {
        throw UnsupportedAxisValue(
            fmt::format("aten_group_norm: dtype={} not in SUPPORTED [BFLOAT16, FLOAT32]", x.dtype()));
    }
    if (x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_group_norm: layout={} not in SUPPORTED [TILE]", x.layout()));
    }
    // The engine checks its own call next (gen_group_norm._validate_call): of what the contract above leaves to it,
    // only x's tile shape can still be refused, a ValueError.
    const auto tile_shape = x.tensor_spec().tile().get_tile_shape();
    if (detail::select_path(attrs, x) == ProgramPath::ENGINE && tile_shape != Tile().get_tile_shape()) {
        throw std::invalid_argument(fmt::format(
            "gen_group_norm: GroupNorm TILE input requires tile shape 32x32, got ({}, {})",
            tile_shape[0],
            tile_shape[1]));
    }
}

AtenGroupNormDeviceOperation::program_factory_t AtenGroupNormDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenGroupNormMeshWorkloadFactory{};
}

void AtenGroupNormDeviceOperation::validate_outputs(const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output_tensors.empty()) {
        return;
    }
    TT_FATAL(
        t.output_tensors.size() == output_index::COUNT,
        "aten_group_norm: output_tensor: expected {} entries (out, mean, rstd), got {}",
        static_cast<uint32_t>(output_index::COUNT),
        t.output_tensors.size());
    const spec_return_value_t specs = compute_output_specs(attrs, t);
    for (uint32_t i = 0; i < output_index::COUNT; ++i) {
        const auto& given = t.output_tensors[i];
        if (!given.has_value()) {
            continue;
        }
        const char* name = kOutputNames[i];
        TT_FATAL(
            specs[i].has_value(),
            "aten_group_norm: output_tensor {} given, but return_stats=False has no {}",
            name,
            name);
        const TensorSpec& want = *specs[i];
        const TensorSpec& got = given->tensor_spec();
        TT_FATAL(given->device() == t.input.device(), "aten_group_norm: output_tensor {} must be on x's device", name);
        TT_FATAL(
            got.logical_shape() == want.logical_shape(),
            "aten_group_norm: output_tensor {} shape {} differs from {}",
            name,
            got.logical_shape(),
            want.logical_shape());
        TT_FATAL(
            got.data_type() == want.data_type(),
            "aten_group_norm: output_tensor {} dtype {} differs from {}",
            name,
            got.data_type(),
            want.data_type());
        TT_FATAL(
            got.layout() == want.layout(),
            "aten_group_norm: output_tensor {} layout {} differs from {}",
            name,
            got.layout(),
            want.layout());
        TT_FATAL(
            got.memory_config() == want.memory_config(),
            "aten_group_norm: output_tensor {} memory_config {} differs from {}",
            name,
            got.memory_config(),
            want.memory_config());
        TT_FATAL(got == want, "aten_group_norm: output_tensor {} spec {} differs from {}", name, got, want);
        // In place is refused: the group's pivot rows and the streamed passes read x tiles that other cores (or a
        // later pass) write.
        TT_FATAL(!overlaps(*given, t.input), "aten_group_norm: output_tensor {} may not share memory with x", name);
        TT_FATAL(
            (!t.weight.has_value() || !overlaps(*given, *t.weight)) &&
                (!t.bias.has_value() || !overlaps(*given, *t.bias)),
            "aten_group_norm: output_tensor {} may not share memory with weight or bias",
            name);
    }
}

void AtenGroupNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The public entry checked the call contract and support; a direct prim caller has not.
    check_support(attrs, t);
    validate_outputs(attrs, t);
}

void AtenGroupNormDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*t*/) {
    // Nothing the key leaves out is left to check: compute_program_hash, which runs on every call before the lookup,
    // has already checked the preallocated outputs (validate_outputs).
}

ttsl::hash::hash_t AtenGroupNormDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // A given output is checked before the plan is solved: a plan that cannot fit must not refuse first.
    validate_outputs(attrs, t);
    // The plan reads free L1 (device state): the key holds the regime that budget gives (integers, solved against
    // layouts memoized per shape), never the free bytes. Every attribute is structural (eps is a compile-time
    // arg) and is hashed; the override writes only addresses.
    const detail::PlanCall call = detail::plan_call(attrs, t);
    auto hash = tt::tt_metal::operation::hash_operation<AtenGroupNormDeviceOperation>(
        attrs.num_samples,
        attrs.channels,
        attrs.hxw,
        attrs.num_groups,
        attrs.eps,
        attrs.return_stats,
        attrs.memory_format,
        attrs.output_memory_config,
        t.input.tensor_spec(),
        t.weight.has_value(),
        t.bias.has_value(),
        call.inputs.path,
        detail::plan_hash_fields(call));
    if (t.weight.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.weight->tensor_spec());
    }
    if (t.bias.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.bias->tensor_spec());
    }
    return hash;
}

AtenGroupNormDeviceOperation::spec_return_value_t AtenGroupNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    spec_return_value_t specs(output_index::COUNT);
    specs[output_index::OUT] = TensorSpec(
        t.input.logical_shape(), TensorLayout(t.input.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
    if (attrs.return_stats) {
        const TensorSpec statistics(
            ttnn::Shape({attrs.num_samples, attrs.num_groups}),
            TensorLayout(t.input.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
        specs[output_index::MEAN] = statistics;
        specs[output_index::RSTD] = statistics;
    }
    return specs;
}

AtenGroupNormDeviceOperation::tensor_return_value_t AtenGroupNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(
        t.output_tensors.empty() || t.output_tensors.size() == output_index::COUNT,
        "aten_group_norm: output_tensor: expected {} entries (out, mean, rstd), got {}",
        static_cast<uint32_t>(output_index::COUNT),
        t.output_tensors.size());
    const spec_return_value_t specs = compute_output_specs(attrs, t);
    tensor_return_value_t outputs(output_index::COUNT);
    // mean / rstd first, then out: the Python's allocation order.
    for (const uint32_t i : {output_index::MEAN, output_index::RSTD, output_index::OUT}) {
        if (!specs[i].has_value()) {
            continue;
        }
        if (!t.output_tensors.empty() && t.output_tensors[i].has_value()) {
            outputs[i] = t.output_tensors[i];
        } else {
            outputs[i] = create_device_tensor(*specs[i], t.input.device());
        }
    }
    return outputs;
}

}  // namespace ttnn::operations::aten_group_norm

namespace ttnn::prim {

std::vector<std::optional<Tensor>> aten_group_norm(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::vector<std::optional<Tensor>>& output_tensors,
    const ttnn::operations::aten_group_norm::AtenGroupNormParams& params) {
    using OperationType = ttnn::operations::aten_group_norm::AtenGroupNormDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{.input = input, .weight = weight, .bias = bias, .output_tensors = output_tensors});
}

}  // namespace ttnn::prim
