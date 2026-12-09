// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_scatter_device_operation.hpp"

namespace ttnn::operations::aten_scatter {

using namespace tt::tt_metal;

namespace {

// The op writes x in place, so a preallocated output must be x itself: x's spec and x's buffer. (The public entry
// copies x into a distinct output_tensor first and launches the op on that output as x.)
void validate_given_output(const AtenScatterInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Tensor& out = *t.output;
    TT_FATAL(
        out.logical_shape() == t.x.logical_shape(),
        "aten_scatter: output_tensor shape {} must be x's {}",
        out.logical_shape(),
        t.x.logical_shape());
    TT_FATAL(
        out.dtype() == t.x.dtype(), "aten_scatter: output_tensor dtype {} must be x's {}", out.dtype(), t.x.dtype());
    TT_FATAL(
        out.layout() == t.x.layout(),
        "aten_scatter: output_tensor layout {} must be x's {}",
        out.layout(),
        t.x.layout());
    TT_FATAL(
        out.memory_config() == t.x.memory_config(),
        "aten_scatter: output_tensor memory_config {} must be x's {}",
        out.memory_config(),
        t.x.memory_config());
    TT_FATAL(
        out.tensor_spec() == t.x.tensor_spec(),
        "aten_scatter: output_tensor spec {} must be x's {}",
        out.tensor_spec(),
        t.x.tensor_spec());
    TT_FATAL(out.device() == t.x.device(), "aten_scatter: output_tensor must be on x's device");
    TT_FATAL(
        out.buffer()->address() == t.x.buffer()->address(),  // smuggled-rta-ok: aliasing check, never a runtime arg
        "aten_scatter: output_tensor must be x's own buffer (the op writes x in place)");
}

}  // namespace

AtenScatterDeviceOperation::program_factory_t AtenScatterDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenScatterProgramFactory{};
}

void AtenScatterDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(t.index.device() == t.x.device(), "aten_scatter: index must be on x's device");
    TT_FATAL(attrs.src_is_value == !t.src.has_value(), "aten_scatter: src_is_value must match the absence of src");
    TT_FATAL(!t.src.has_value() || t.src->device() == t.x.device(), "aten_scatter: src must be on x's device");
    TT_FATAL(attrs.dim < t.x.logical_shape().rank(), "aten_scatter: dim {} is outside x's rank", attrs.dim);
    validate_given_output(t);
}

void AtenScatterDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    validate_given_output(t);
}

ttsl::hash::hash_t AtenScatterDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // value_bits is left out: override_runtime_arguments re-applies it on every hit. Every other attribute and
    // every input spec shape the program (the variant, the plan, the CB sizes, the compile-time args).
    auto hash = tt::tt_metal::operation::hash_operation<AtenScatterDeviceOperation>(
        attrs.mode,
        attrs.dim,
        attrs.reduce,
        attrs.include_self,
        attrs.src_is_value,
        t.x.tensor_spec(),
        t.index.tensor_spec(),
        t.src.has_value());
    if (t.src.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.src->tensor_spec());
    }
    return hash;
}

AtenScatterDeviceOperation::spec_return_value_t AtenScatterDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    return t.x.tensor_spec();
}

AtenScatterDeviceOperation::tensor_return_value_t AtenScatterDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    // In place: x is the output (a given output_tensor is validated to be x itself).
    return t.output.has_value() ? *t.output : t.x;
}

}  // namespace ttnn::operations::aten_scatter

namespace ttnn::prim {

Tensor aten_scatter(
    const Tensor& x,
    const Tensor& index,
    const std::optional<Tensor>& src,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_scatter::AtenScatterParams& params) {
    using OperationType = ttnn::operations::aten_scatter::AtenScatterDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.x = x, .index = index, .src = src, .output = output});
}

}  // namespace ttnn::prim
