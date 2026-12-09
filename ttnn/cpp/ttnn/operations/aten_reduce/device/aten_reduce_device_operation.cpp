// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_reduce_device_operation.hpp"

#include <fmt/format.h>

#include "aten_reduce_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_reduce {

using namespace tt::tt_metal;

namespace {

std::vector<uint32_t> logical_dims(const Tensor& t) {
    const auto& shape = t.logical_shape();
    std::vector<uint32_t> dims(shape.rank());
    for (uint32_t i = 0; i < shape.rank(); ++i) {
        dims[i] = shape[i];
    }
    return dims;
}

// In place is refused: a core may write an output page while another core still reads that page of x.
void refuse_aliasing(const Tensor& input, const std::optional<Tensor>& output, std::string_view which) {
    if (!output.has_value()) {
        return;
    }
    const Buffer* in = input.buffer();
    const Buffer* out = output->buffer();
    if (in->buffer_type() != out->buffer_type()) {
        return;
    }
    const uint64_t in_begin = in->address();    // smuggled-rta-ok: overlap check only, never a kernel argument
    const uint64_t out_begin = out->address();  // smuggled-rta-ok: overlap check only, never a kernel argument
    const uint64_t in_end = in_begin + in->aligned_size_per_bank();
    const uint64_t out_end = out_begin + out->aligned_size_per_bank();
    TT_FATAL(
        out_end <= in_begin || in_end <= out_begin,
        "aten_reduce: output_tensor ({}) shares memory with x; in-place reduction is not supported",
        which);
}

// The program cache key holds the output's spec, not its device: checked on a hit as well as on a miss.
void check_output_device(const Tensor& input, const std::optional<Tensor>& given, std::string_view which) {
    if (!given.has_value()) {
        return;
    }
    TT_FATAL(given->device() == input.device(), "aten_reduce: output_tensor ({}) must be on x's device", which);
}

void check_given_output(
    const Tensor& input,
    const std::optional<Tensor>& given,
    const std::optional<TensorSpec>& spec,
    std::string_view which) {
    if (!given.has_value()) {
        return;
    }
    TT_FATAL(spec.has_value(), "aten_reduce: output_tensor ({}) given for an op without that output", which);
    const Tensor& out = *given;
    check_output_device(input, given, which);
    TT_FATAL(
        out.logical_shape() == spec->logical_shape(),
        "aten_reduce: output_tensor ({}) shape {} differs from {}",
        which,
        out.logical_shape(),
        spec->logical_shape());
    TT_FATAL(
        out.dtype() == spec->data_type(),
        "aten_reduce: output_tensor ({}) dtype {} differs from {}",
        which,
        out.dtype(),
        spec->data_type());
    TT_FATAL(
        out.layout() == spec->layout(),
        "aten_reduce: output_tensor ({}) layout {} differs from {}",
        which,
        out.layout(),
        spec->layout());
    TT_FATAL(
        out.memory_config() == spec->memory_config(),
        "aten_reduce: output_tensor ({}) memory config {} differs from {}",
        which,
        out.memory_config(),
        spec->memory_config());
    TT_FATAL(
        out.tensor_spec() == *spec,
        "aten_reduce: output_tensor ({}) spec {} differs from {}",
        which,
        out.tensor_spec(),
        *spec);
}

}  // namespace

bool returns_values(ReduceOp op) { return op != ReduceOp::ARGMAX && op != ReduceOp::ARGMIN; }

bool returns_indices(ReduceOp op) {
    return op == ReduceOp::MAX || op == ReduceOp::MIN || op == ReduceOp::ARGMAX || op == ReduceOp::ARGMIN;
}

void check_support(const Tensor& input) {
    if (input.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(
            fmt::format("aten_reduce: layout={} not in SUPPORTED [Layout.TILE]", input.layout()));
    }
}

AtenReduceDeviceOperation::program_factory_t AtenReduceDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenReduceProgramFactory{};
}

void AtenReduceDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The entry ran the Python contract; a direct prim caller has not: what the program relies on.
    check_support(t.input);
    TT_FATAL(!t.input.memory_config().is_sharded(), "aten_reduce: x must be interleaved, not sharded");
    TT_FATAL(!attrs.output_memory_config.is_sharded(), "aten_reduce: memory_config must be interleaved, not sharded");
    TT_FATAL(!attrs.reduced_dims.empty(), "aten_reduce: dims is empty");
    for (const uint32_t d : attrs.reduced_dims) {
        TT_FATAL(d < t.input.logical_shape().rank(), "aten_reduce: dim {} out of range", d);
    }
    const auto specs = compute_output_specs(attrs, t);
    check_given_output(t.input, t.values_output, specs[output_slot::VALUES], "values");
    check_given_output(t.input, t.indices_output, specs[output_slot::INDICES], "indices");
    refuse_aliasing(t.input, t.values_output, "values");
    refuse_aliasing(t.input, t.indices_output, "indices");
}

void AtenReduceDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    check_output_device(t.input, t.values_output, "values");
    check_output_device(t.input, t.indices_output, "indices");
    refuse_aliasing(t.input, t.values_output, "values");
    refuse_aliasing(t.input, t.indices_output, "indices");
}

AtenReduceDeviceOperation::spec_return_value_t AtenReduceDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const std::vector<uint32_t> out_dims =
        planner::output_shape(logical_dims(t.input), attrs.reduced_dims, attrs.keepdim);
    const ttnn::Shape out_shape(out_dims);
    auto spec_of = [&](DataType dtype) {
        return TensorSpec(out_shape, TensorLayout(dtype, PageConfig(Layout::TILE), attrs.output_memory_config));
    };
    spec_return_value_t specs(2);
    if (returns_values(attrs.op)) {
        specs[output_slot::VALUES] = spec_of(planner::result_dtype(attrs.op, attrs.src, t.input.dtype()));
    }
    if (returns_indices(attrs.op)) {
        specs[output_slot::INDICES] = spec_of(DataType::INT32);
    }
    return specs;
}

AtenReduceDeviceOperation::tensor_return_value_t AtenReduceDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto specs = compute_output_specs(attrs, t);
    tensor_return_value_t outputs(2);
    auto make = [&](size_t slot, const std::optional<Tensor>& given) {
        if (!specs[slot].has_value()) {
            return;
        }
        outputs[slot] = given.has_value() ? *given : create_device_tensor(*specs[slot], t.input.device());
    };
    make(output_slot::VALUES, t.values_output);
    make(output_slot::INDICES, t.indices_output);
    return outputs;
}

}  // namespace ttnn::operations::aten_reduce

namespace ttnn::prim {

ttnn::operations::aten_reduce::AtenReduceOutputs aten_reduce(
    const Tensor& input,
    const std::optional<Tensor>& values_output,
    const std::optional<Tensor>& indices_output,
    const ttnn::operations::aten_reduce::AtenReduceParams& params) {
    using OperationType = ttnn::operations::aten_reduce::AtenReduceDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{.input = input, .values_output = values_output, .indices_output = indices_output});
}

}  // namespace ttnn::prim
