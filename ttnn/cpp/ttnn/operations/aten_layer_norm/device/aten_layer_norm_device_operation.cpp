// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_layer_norm_device_operation.hpp"

#include <array>

#include <fmt/format.h>

#include "aten_layer_norm_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_layer_norm {

using namespace tt::tt_metal;

namespace {

bool is_supported_dtype(DataType dtype) { return dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32; }

// Two tensors on one device whose buffers overlap (a view of the same buffer included).
bool shares_memory(const Tensor& a, const Tensor& b) {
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

void check_support(const AtenLayerNormParams& attrs, const AtenLayerNormInputs& t) {
    const Tensor& x = t.input;
    if (!is_supported_dtype(x.dtype())) {
        throw UnsupportedAxisValue(
            fmt::format("aten_layer_norm: dtype={} not in SUPPORTED [BFLOAT16, FLOAT32]", x.dtype()));
    }
    if (x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_layer_norm: layout={} not in SUPPORTED [TILE]", x.layout()));
    }
    // A zero-volume x is planned like any other (select_plan ran for it): the plan refuses it, stops it where the
    // Python's arithmetic failed (the exact split of no tile-rows), or places no core and the entry launches nothing.
    const detail::Plan& plan =
        detail::solve_plan(detail::plan_inputs(x, t.weight, t.bias, attrs.stats, attrs.normalized_dims));
    if (!plan.exact_statistics || plan.emit_statistics != attrs.stats) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_layer_norm: no exact-statistics plan for this call (regime '{}', {} width tiles per {}): not built "
            "at the bar",
            plan.regime,
            plan.tensor_width_tiles,
            attrs.normalized_dims >= 2 ? "group" : "row"));
    }
}

AtenLayerNormDeviceOperation::program_factory_t AtenLayerNormDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenLayerNormMeshWorkloadFactory{};
}

void AtenLayerNormDeviceOperation::validate_outputs(const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output_tensors.empty()) {
        return;
    }
    TT_FATAL(
        t.output_tensors.size() == output_index::COUNT,
        "aten_layer_norm: output_tensor: expected {} entries (out, mean, rstd), got {}",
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
            specs[i].has_value(), "aten_layer_norm: output_tensor {} given, but stats=False has no {}", name, name);
        const TensorSpec& want = *specs[i];
        const TensorSpec& got = given->tensor_spec();
        TT_FATAL(given->device() == t.input.device(), "aten_layer_norm: output_tensor {} must be on x's device", name);
        TT_FATAL(
            got.logical_shape() == want.logical_shape(),
            "aten_layer_norm: output_tensor {} shape {} differs from {}",
            name,
            got.logical_shape(),
            want.logical_shape());
        TT_FATAL(
            got.data_type() == want.data_type(),
            "aten_layer_norm: output_tensor {} dtype {} differs from {}",
            name,
            got.data_type(),
            want.data_type());
        TT_FATAL(
            got.layout() == want.layout(),
            "aten_layer_norm: output_tensor {} layout {} differs from {}",
            name,
            got.layout(),
            want.layout());
        TT_FATAL(
            got.memory_config() == want.memory_config(),
            "aten_layer_norm: output_tensor {} memory_config {} differs from {}",
            name,
            got.memory_config(),
            want.memory_config());
        TT_FATAL(got == want, "aten_layer_norm: output_tensor {} spec {} differs from {}", name, got, want);
        // out in place over x: every core reads each tile of its rows before it writes that tile, and no core
        // reads another core's tiles. mean / rstd are written ahead of a row's reads elsewhere: refused.
        TT_FATAL(
            i == output_index::OUT || !shares_memory(*given, t.input),
            "aten_layer_norm: output_tensor {} may not share memory with x",
            name);
        TT_FATAL(
            (!t.weight.has_value() || !shares_memory(*given, *t.weight)) &&
                (!t.bias.has_value() || !shares_memory(*given, *t.bias)),
            "aten_layer_norm: output_tensor {} may not share memory with weight or bias",
            name);
    }
}

void AtenLayerNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The public entry checked the call and the support contract; a direct prim caller has not.
    check_support(attrs, t);
    validate_outputs(attrs, t);
}

void AtenLayerNormDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    validate_outputs(attrs, t);
}

ttsl::hash::hash_t AtenLayerNormDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // eps is left out: it is a compute common runtime arg, re-applied by override_runtime_arguments on every hit.
    // Everything else that shapes the program is here: k, stats, the outputs' placement and the specs of x,
    // weight and bias (the plan reads only these and the device's grid, which a program cache never changes).
    // The outputs' specs follow from these; a given output must match them (validate_outputs).
    auto hash = tt::tt_metal::operation::hash_operation<AtenLayerNormDeviceOperation>(
        attrs.normalized_dims,
        attrs.stats,
        attrs.output_memory_config,
        t.input.tensor_spec(),
        t.weight.has_value(),
        t.bias.has_value());
    if (t.weight.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.weight->tensor_spec());
    }
    if (t.bias.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.bias->tensor_spec());
    }
    return hash;
}

AtenLayerNormDeviceOperation::spec_return_value_t AtenLayerNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto& shape = t.input.logical_shape();
    spec_return_value_t specs(output_index::COUNT);
    specs[output_index::OUT] =
        TensorSpec(shape, TensorLayout(t.input.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
    if (attrs.stats) {
        ttsl::SmallVector<uint32_t> dims;
        const size_t rank = shape.rank();
        for (size_t i = 0; i < rank; ++i) {
            dims.push_back(i + attrs.normalized_dims < rank ? shape[static_cast<int32_t>(i)] : 1u);
        }
        const TensorSpec statistics(
            ttnn::Shape(std::move(dims)),
            TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), attrs.output_memory_config));
        specs[output_index::MEAN] = statistics;
        specs[output_index::RSTD] = statistics;
    }
    return specs;
}

AtenLayerNormDeviceOperation::tensor_return_value_t AtenLayerNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The framework allocates before it validates: the list's size is checked before it is indexed.
    TT_FATAL(
        t.output_tensors.empty() || t.output_tensors.size() == output_index::COUNT,
        "aten_layer_norm: output_tensor: expected {} entries (out, mean, rstd), got {}",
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

}  // namespace ttnn::operations::aten_layer_norm

namespace ttnn::prim {

std::vector<std::optional<Tensor>> aten_layer_norm(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::vector<std::optional<Tensor>>& output_tensors,
    const ttnn::operations::aten_layer_norm::AtenLayerNormParams& params) {
    using OperationType = ttnn::operations::aten_layer_norm::AtenLayerNormDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{.input = input, .weight = weight, .bias = bias, .output_tensors = output_tensors});
}

}  // namespace ttnn::prim
