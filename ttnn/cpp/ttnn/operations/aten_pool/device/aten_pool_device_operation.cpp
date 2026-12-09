// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_pool_device_operation.hpp"

#include <fmt/format.h>

#include "aten_pool_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_pool {

using namespace tt::tt_metal;

namespace {

TensorSpec pool_output_spec(const AtenPoolParams& attrs, const Tensor& x, DataType dtype) {
    const auto& logical = x.logical_shape();
    std::vector<uint32_t> x_shape(logical.cbegin(), logical.cend());
    const std::vector<uint32_t> out_shape = pool_output_shape(x_shape, attrs);
    return TensorSpec(
        ttnn::Shape(out_shape), TensorLayout(dtype, PageConfig(Layout::TILE), attrs.output_memory_config));
}

void check_output_spec(const Tensor& given, const TensorSpec& expected, const char* name) {
    TT_FATAL(
        given.logical_shape() == expected.logical_shape(),
        "aten_pool: output_tensor {} shape {} differs from {}",
        name,
        given.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        given.dtype() == expected.data_type(),
        "aten_pool: output_tensor {} dtype {} differs from {}",
        name,
        given.dtype(),
        expected.data_type());
    TT_FATAL(
        given.layout() == expected.layout(),
        "aten_pool: output_tensor {} layout {} differs from {}",
        name,
        given.layout(),
        expected.layout());
    TT_FATAL(
        given.memory_config() == expected.memory_config(),
        "aten_pool: output_tensor {} memory_config {} differs from {}",
        name,
        given.memory_config(),
        expected.memory_config());
    TT_FATAL(given.tensor_spec() == expected, "aten_pool: output_tensor {} tile differs from the op's output", name);
}

// In place is refused: other cores read the input tiles of overlapping windows after a core has written its
// output tiles. Compares per-bank address ranges, so a view of x is caught too.
void check_no_alias(const Tensor& x, const Tensor& out) {
    TT_FATAL(out.device() == x.device(), "aten_pool: output_tensor must be on x's device");
    const Buffer* xb = x.buffer();
    const Buffer* ob = out.buffer();
    if (xb->buffer_type() != ob->buffer_type()) {
        return;
    }
    const uint64_t x_lo = xb->address();
    const uint64_t x_hi = x_lo + xb->aligned_size_per_bank();
    const uint64_t o_lo = ob->address();
    const uint64_t o_hi = o_lo + ob->aligned_size_per_bank();
    TT_FATAL(o_hi <= x_lo || x_hi <= o_lo, "aten_pool: output_tensor must not share memory with x (no in place)");
}

void check_placement(const AtenPoolInputs& t) {
    if (t.output.has_value()) {
        check_no_alias(t.input, *t.output);
    }
    if (t.output_indices.has_value()) {
        check_no_alias(t.input, *t.output_indices);
    }
}

}  // namespace

void check_support(const Tensor& x) {
    if (x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_pool: layout={} not in SUPPORTED [Layout.TILE]", x.layout()));
    }
}

AtenPoolDeviceOperation::program_factory_t AtenPoolDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenPoolProgramFactory{};
}

void AtenPoolDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_support(t.input);
    TT_FATAL(
        attrs.return_indices || !t.output_indices.has_value(),
        "aten_pool: output_tensor for the indices given without return_indices");
    const auto specs = compute_output_specs(attrs, t);
    if (t.output.has_value()) {
        check_output_spec(*t.output, specs[0], "(values)");
    }
    if (t.output_indices.has_value()) {
        check_output_spec(*t.output_indices, specs[1], "(indices)");
    }
    check_placement(t);
    (void)solve_plan(make_plan_key(attrs, t.input));  // FootprintDoesNotFit, as the Python's solve_blocks
}

void AtenPoolDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    check_placement(t);
}

AtenPoolDeviceOperation::spec_return_value_t AtenPoolDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    spec_return_value_t specs{pool_output_spec(attrs, t.input, t.input.dtype())};
    if (attrs.return_indices) {
        specs.push_back(pool_output_spec(attrs, t.input, DataType::INT32));
    }
    return specs;
}

AtenPoolDeviceOperation::tensor_return_value_t AtenPoolDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto specs = compute_output_specs(attrs, t);
    tensor_return_value_t outputs;
    outputs.reserve(specs.size());
    outputs.push_back(t.output.has_value() ? *t.output : create_device_tensor(specs[0], t.input.device()));
    if (attrs.return_indices) {
        outputs.push_back(
            t.output_indices.has_value() ? *t.output_indices : create_device_tensor(specs[1], t.input.device()));
    }
    return outputs;
}

}  // namespace ttnn::operations::aten_pool

namespace ttnn::prim {

std::vector<Tensor> aten_pool(
    const Tensor& x,
    const std::optional<Tensor>& output,
    const std::optional<Tensor>& output_indices,
    const ttnn::operations::aten_pool::AtenPoolParams& params) {
    using OperationType = ttnn::operations::aten_pool::AtenPoolDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.input = x, .output = output, .output_indices = output_indices});
}

}  // namespace ttnn::prim
