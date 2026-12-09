// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cumsum_device_operation.hpp"

#include <stdexcept>

#include <fmt/format.h>

namespace ttnn::operations::aten_cumsum {

using namespace tt::tt_metal;

namespace {

// A given output matches the spec the op would allocate, field by field. Miss only: the program hash covers the
// output's tensor_spec, so a hit already has the spec this check accepted.
void check_output_spec(const AtenCumsumParams& attrs, const AtenCumsumInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Tensor& out = *t.output;
    const TensorSpec expected = AtenCumsumDeviceOperation::compute_output_specs(attrs, t);
    TT_FATAL(
        out.logical_shape() == expected.logical_shape(),
        "aten_cumsum: output_tensor shape {} does not match {}",
        out.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        out.dtype() == expected.data_type(),
        "aten_cumsum: output_tensor dtype {} does not match {}",
        out.dtype(),
        expected.data_type());
    TT_FATAL(
        out.layout() == expected.layout(),
        "aten_cumsum: output_tensor layout {} does not match {}",
        out.layout(),
        expected.layout());
    TT_FATAL(
        out.memory_config() == expected.memory_config(),
        "aten_cumsum: output_tensor memory_config {} does not match {}",
        out.memory_config(),
        expected.memory_config());
    TT_FATAL(
        out.tensor_spec() == expected,
        "aten_cumsum: output_tensor spec {} does not match {}",
        out.tensor_spec(),
        expected);
}

// A given output is on x's device and never shares x's buffer: the row0_compact writer pads output pages other cores
// still read x's row 0 from (an L1 output from t = 0), so no read-before-write order holds across cores. Neither the
// device nor the address is in the program hash, so this runs on a hit too.
void check_output_placement(const AtenCumsumInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Tensor& out = *t.output;
    TT_FATAL(out.device() == t.x.device(), "aten_cumsum: output_tensor must be on x's device");
    const bool same_memory =
        out.buffer()->buffer_type() == t.x.buffer()->buffer_type() &&
        out.buffer()->address() == t.x.buffer()->address();  // smuggled-rta-ok: in-place check, not a runtime arg
    TT_FATAL(!same_memory, "aten_cumsum: output_tensor must not share x's buffer (in place is not supported)");
}

}  // namespace

void check_support(const AtenCumsumParams& attrs, const AtenCumsumInputs& t) {
    if (t.x.memory_config().is_sharded()) {
        throw std::invalid_argument("aten_cumsum: sharded x is not supported (interleaved DRAM or L1 only)");
    }
    if (attrs.output_memory_config.is_sharded()) {
        throw std::invalid_argument("aten_cumsum: memory_config must be interleaved (DRAM or L1), not sharded");
    }
    if (t.x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_cumsum: layout={} not in SUPPORTED [Layout.TILE]", t.x.layout()));
    }
}

AtenCumsumDeviceOperation::program_factory_t AtenCumsumDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenCumsumProgramFactory{};
}

void AtenCumsumDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_support(attrs, t);
    check_output_spec(attrs, t);
    check_output_placement(t);
}

void AtenCumsumDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    check_output_placement(t);
}

AtenCumsumDeviceOperation::spec_return_value_t AtenCumsumDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    return TensorSpec(
        t.x.logical_shape(), TensorLayout(attrs.output_dtype, PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenCumsumDeviceOperation::tensor_return_value_t AtenCumsumDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.x.device());
}

}  // namespace ttnn::operations::aten_cumsum

namespace ttnn::prim {

Tensor aten_cumsum(
    const Tensor& x,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_cumsum::AtenCumsumParams& params) {
    using OperationType = ttnn::operations::aten_cumsum::AtenCumsumDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.x = x, .output = output});
}

}  // namespace ttnn::prim
