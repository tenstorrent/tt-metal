// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_softmax_device_operation.hpp"

#include <fmt/format.h>

#include "aten_softmax_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_softmax {

using namespace tt::tt_metal;

namespace {

void check_output_tensor(const AtenSoftmaxParams& attrs, const AtenSoftmaxInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Tensor& out = *t.output;
    const TensorSpec want = AtenSoftmaxDeviceOperation::compute_output_specs(attrs, t);
    TT_FATAL(
        out.logical_shape() == want.logical_shape(),
        "aten_softmax: output_tensor shape {} differs from {}",
        out.logical_shape(),
        want.logical_shape());
    TT_FATAL(
        out.dtype() == want.data_type(),
        "aten_softmax: output_tensor dtype {} differs from {}",
        out.dtype(),
        want.data_type());
    TT_FATAL(
        out.layout() == want.layout(),
        "aten_softmax: output_tensor layout {} differs from {}",
        out.layout(),
        want.layout());
    TT_FATAL(out.tensor_spec().tile() == want.tile(), "aten_softmax: output_tensor tile differs from the op's tile");
    TT_FATAL(
        out.memory_config() == want.memory_config(),
        "aten_softmax: output_tensor memory_config {} differs from {}",
        out.memory_config(),
        want.memory_config());
}

// In place is refused: the streamed regimes read x twice and an exchange group's cores read and write the same
// tile rows at different times, so a core can overwrite an x tile another read has not consumed yet.
void check_not_in_place(const AtenSoftmaxInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Buffer* out = t.output->buffer();
    const Buffer* in = t.input.buffer();
    const DeviceAddr out_begin = out->address();  // smuggled-rta-ok: aliasing check compares ranges, not a kernel arg
    const DeviceAddr in_begin = in->address();  // smuggled-rta-ok: aliasing check compares ranges, not a kernel arg
    TT_FATAL(
        !(out->buffer_type() == in->buffer_type() && t.output->device() == t.input.device() &&
          out_begin < in_begin + in->aligned_size_per_bank() && in_begin < out_begin + out->aligned_size_per_bank()),
        "aten_softmax: output_tensor must not share memory with x (in place is not supported)");
}

}  // namespace

void check_support(const AtenSoftmaxParams& /*attrs*/, const AtenSoftmaxInputs& t) {
    const DataType dtype = t.input.dtype();
    if (dtype != DataType::FLOAT32 && dtype != DataType::BFLOAT16) {
        throw UnsupportedAxisValue(fmt::format("aten_softmax: dtype={} not in SUPPORTED [FLOAT32, BFLOAT16]", dtype));
    }
    if (t.input.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_softmax: layout={} not in SUPPORTED [TILE]", t.input.layout()));
    }
}

AtenSoftmaxDeviceOperation::program_factory_t AtenSoftmaxDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenSoftmaxProgramFactory{};
}

void AtenSoftmaxDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_support(attrs, t);
    TT_FATAL(
        attrs.dim < t.input.logical_shape().rank(),
        "aten_softmax: dim {} out of range for a rank-{} x",
        attrs.dim,
        t.input.logical_shape().rank());
    TT_FATAL(!t.input.memory_config().is_sharded(), "aten_softmax: a sharded x is not valid");
    TT_FATAL(!attrs.output_memory_config.is_sharded(), "aten_softmax: a sharded output memory_config is not valid");
    check_output_tensor(attrs, t);
    check_not_in_place(t);
    // The planner's asserts (geometry, L1 fit) before anything is built; memoized, so the factory reuses it.
    static_cast<void>(planner::solve_plan(plan_inputs(attrs, t)));
}

void AtenSoftmaxDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    check_not_in_place(t);
}

AtenSoftmaxDeviceOperation::spec_return_value_t AtenSoftmaxDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    return TensorSpec(
        t.input.logical_shape(), TensorLayout(t.input.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenSoftmaxDeviceOperation::tensor_return_value_t AtenSoftmaxDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.input.device());
}

}  // namespace ttnn::operations::aten_softmax

namespace ttnn::prim {

Tensor aten_softmax(
    const Tensor& input,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_softmax::AtenSoftmaxParams& params) {
    using OperationType = ttnn::operations::aten_softmax::AtenSoftmaxDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.input = input, .output = output});
}

}  // namespace ttnn::prim
