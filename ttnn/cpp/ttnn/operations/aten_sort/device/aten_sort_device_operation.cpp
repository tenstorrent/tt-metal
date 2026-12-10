// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_sort_device_operation.hpp"

#include <string_view>

#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_sort {

using namespace tt::tt_metal;

namespace {

// A preallocated output must be exactly what the op would allocate; it may not share the input's buffer (the
// writers read x for nan_patch after other cores wrote output tiles).
void check_given_output(
    const std::optional<Tensor>& given, const TensorSpec& expected, const Tensor& input, std::string_view name) {
    if (!given.has_value()) {
        return;
    }
    const TensorSpec& spec = given->tensor_spec();
    TT_FATAL(
        spec.logical_shape() == expected.logical_shape(),
        "aten_sort: output_tensor ({}) shape {} does not match {}",
        name,
        spec.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        spec.data_type() == expected.data_type(),
        "aten_sort: output_tensor ({}) dtype {} does not match {}",
        name,
        spec.data_type(),
        expected.data_type());
    TT_FATAL(
        spec.layout() == expected.layout(),
        "aten_sort: output_tensor ({}) layout {} does not match {}",
        name,
        spec.layout(),
        expected.layout());
    TT_FATAL(
        spec.memory_config() == expected.memory_config(),
        "aten_sort: output_tensor ({}) memory_config {} does not match {}",
        name,
        spec.memory_config(),
        expected.memory_config());
    TT_FATAL(spec == expected, "aten_sort: output_tensor ({}) spec {} does not match {}", name, spec, expected);
    TT_FATAL(given->device() == input.device(), "aten_sort: output_tensor ({}) must be on the input's device", name);
    TT_FATAL(
        given->buffer() != input.buffer(),
        "aten_sort: output_tensor ({}) may not share the input's buffer (in place is refused)",
        name);
}

void check_given_outputs(const AtenSortParams& attrs, const AtenSortInputs& t) {
    if (!t.values_output.has_value() && !t.indices_output.has_value()) {
        return;
    }
    const auto specs = AtenSortDeviceOperation::compute_output_specs(attrs, t);
    check_given_output(t.values_output, specs[0], t.input, "values");
    check_given_output(t.indices_output, specs[1], t.input, "indices");
    if (t.values_output.has_value() && t.indices_output.has_value()) {
        TT_FATAL(
            t.values_output->buffer() != t.indices_output->buffer(),
            "aten_sort: output_tensor values and indices may not share a buffer");
    }
}

}  // namespace

AtenSortDeviceOperation::program_factory_t AtenSortDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenSortProgramFactory{};
}

void AtenSortDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const uint32_t rank = t.input.logical_shape().rank();
    TT_FATAL(rank >= 1 && attrs.dim < rank, "aten_sort: dim {} out of range for rank {}", attrs.dim, rank);
    TT_FATAL(t.input.layout() == Layout::TILE, "aten_sort: x must be TILE layout");
    TT_FATAL(
        !attrs.is_topk || (attrs.k >= 1 && attrs.k <= t.input.logical_shape()[attrs.dim]),
        "aten_sort: k {} out of range",
        attrs.k);
    check_given_outputs(attrs, t);
}

void AtenSortDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The key fixed everything structural; only the preallocated outputs' placement can differ.
    check_given_outputs(attrs, t);
}

ttsl::hash::hash_t AtenSortDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // Every attribute and x's spec (shape, dtype, layout, tile, memory config) shape the program. The preallocated
    // outputs are left out: a given output has exactly the spec the op would allocate (both validators refuse any
    // other), so whether one was given changes no program, and override_runtime_arguments writes the outputs'
    // addresses on every hit.
    return tt::tt_metal::operation::hash_operation<AtenSortDeviceOperation>(
        attrs.dim, attrs.descending, attrs.is_topk, attrs.k, attrs.output_memory_config, t.input.tensor_spec());
}

AtenSortDeviceOperation::spec_return_value_t AtenSortDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    ttnn::Shape out_shape = t.input.logical_shape();
    if (attrs.is_topk) {
        out_shape[attrs.dim] = attrs.k;
    }
    return {
        TensorSpec(out_shape, TensorLayout(t.input.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config)),
        TensorSpec(out_shape, TensorLayout(DataType::INT32, PageConfig(Layout::TILE), attrs.output_memory_config)),
    };
}

AtenSortDeviceOperation::tensor_return_value_t AtenSortDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto specs = compute_output_specs(attrs, t);
    auto* device = t.input.device();
    return {
        t.values_output.has_value() ? *t.values_output : create_device_tensor(specs[0], device),
        t.indices_output.has_value() ? *t.indices_output : create_device_tensor(specs[1], device),
    };
}

}  // namespace ttnn::operations::aten_sort

namespace ttnn::prim {

std::vector<Tensor> aten_sort(
    const Tensor& input,
    const std::optional<Tensor>& values_output,
    const std::optional<Tensor>& indices_output,
    const ttnn::operations::aten_sort::AtenSortParams& params) {
    using OperationType = ttnn::operations::aten_sort::AtenSortDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{.input = input, .values_output = values_output, .indices_output = indices_output});
}

}  // namespace ttnn::prim
