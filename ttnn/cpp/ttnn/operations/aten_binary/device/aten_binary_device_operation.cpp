// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_binary_device_operation.hpp"

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>

#include "aten_binary_planner.hpp"

namespace ttnn::operations::aten_binary {

using namespace tt::tt_metal;

namespace {

bool is_32x32(const Tensor& t) {
    const auto tile = t.tensor_spec().tile().get_tile_shape();
    return tile[0] == tt::constants::TILE_HEIGHT && tile[1] == tt::constants::TILE_WIDTH;
}

// The program runs on a's device with the output's address in it. Not in the key: checked on every call.
void validate_output_device(const AtenBinaryInputs& t) {
    TT_FATAL(
        !t.output.has_value() || t.output->device() == t.a.device(),
        "aten_binary: output_tensor must be on a's device");
}

void validate_output(const AtenBinaryParams& attrs, const AtenBinaryInputs& t) {
    validate_output_device(t);
    if (!t.output.has_value()) {
        return;
    }
    const Tensor& out = *t.output;
    const TensorSpec expected = AtenBinaryDeviceOperation::compute_output_specs(attrs, t);
    TT_FATAL(
        out.logical_shape() == expected.logical_shape(),
        "aten_binary: output_tensor shape {} does not match {}",
        out.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        out.dtype() == expected.data_type(),
        "aten_binary: output_tensor dtype {} does not match {}",
        out.dtype(),
        expected.data_type());
    TT_FATAL(
        out.layout() == expected.layout(),
        "aten_binary: output_tensor layout {} does not match {}",
        out.layout(),
        expected.layout());
    TT_FATAL(
        out.memory_config() == expected.memory_config(),
        "aten_binary: output_tensor memory config {} does not match {}",
        out.memory_config(),
        expected.memory_config());
    TT_FATAL(
        out.tensor_spec() == expected,
        "aten_binary: output_tensor spec {} does not match {}",
        out.tensor_spec(),
        expected);
    // In place (output sharing a's or b's buffer) is allowed: every core reads each a / b tile of its own range
    // before compute produces and the writer writes that tile; an aliased b has a's shape, so it is read 1:1 too.
}

}  // namespace

void check_support(const AtenBinaryParams& attrs, const AtenBinaryInputs& t) {
    const DataType dtype = t.a.dtype();
    if (dtype != DataType::FLOAT32 && dtype != DataType::BFLOAT16 && dtype != DataType::INT32) {
        throw UnsupportedAxisValue(
            fmt::format("aten_binary: dtype={} not in SUPPORTED [FLOAT32, BFLOAT16, INT32]", dtype));
    }
    if (t.a.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_binary: layout={} not in SUPPORTED [TILE]", t.a.layout()));
    }
    // broadcast and alignment: every tag value is SUPPORTED.
    if (t.a.memory_config().is_sharded() || (t.b.has_value() && t.b->memory_config().is_sharded())) {
        throw UnsupportedAxisValue("aten_binary: sharded inputs are not supported (interleaved only)");
    }
    if (attrs.output_memory_config.is_sharded()) {
        throw UnsupportedAxisValue("aten_binary: a sharded output memory_config is not supported");
    }
    if (!is_32x32(t.a) || (t.b.has_value() && !is_32x32(*t.b))) {
        const Tensor& bad = is_32x32(t.a) ? *t.b : t.a;
        const auto tile = bad.tensor_spec().tile().get_tile_shape();
        throw UnsupportedAxisValue(
            fmt::format("aten_binary: only 32x32 tiles are supported, got ({}, {})", tile[0], tile[1]));
    }
    if (t.b.has_value()) {
        const auto& a_shape = t.a.logical_shape();
        const auto& b_shape = t.b->logical_shape();
        const auto groups = planner::merged_lead_groups(
            planner::Dims(a_shape.cbegin(), a_shape.cend()), planner::Dims(b_shape.cbegin(), b_shape.cend()));
        if (groups.size() > ::aten_binary::MAX_B_LEAD_GROUPS) {
            throw UnsupportedAxisValue(fmt::format(
                "aten_binary: more than {} merged leading broadcast groups for a{} and b{}",
                ::aten_binary::MAX_B_LEAD_GROUPS,
                t.a.logical_shape(),
                t.b->logical_shape()));
        }
    }
}

AtenBinaryDeviceOperation::program_factory_t AtenBinaryDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenBinaryProgramFactory{};
}

void AtenBinaryDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_support(attrs, t);
    validate_output(attrs, t);
}

void AtenBinaryDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    validate_output_device(t);
}

ttsl::hash::hash_t AtenBinaryDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // Left out: alpha_word and b_word (per-call words; override_runtime_arguments rewrites compute_common
    // ALPHA_BITS / B_SCALAR_BITS on every hit). Everything structural is hashed.
    auto hash = tt::tt_metal::operation::hash_operation<AtenBinaryDeviceOperation>(
        attrs.op,
        attrs.has_alpha,
        attrs.output_memory_config,
        t.a.tensor_spec(),
        t.b.has_value(),
        t.output.has_value());
    if (t.b.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.b->tensor_spec());
    }
    if (t.output.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.output->tensor_spec());
    }
    return hash;
}

AtenBinaryDeviceOperation::spec_return_value_t AtenBinaryDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    return TensorSpec(
        t.a.logical_shape(), TensorLayout(t.a.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenBinaryDeviceOperation::tensor_return_value_t AtenBinaryDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.a.device());
}

}  // namespace ttnn::operations::aten_binary

namespace ttnn::prim {

Tensor aten_binary(
    const Tensor& a,
    const std::optional<Tensor>& b,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_binary::AtenBinaryParams& params) {
    using OperationType = ttnn::operations::aten_binary::AtenBinaryDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.a = a, .b = b, .output = output});
}

}  // namespace ttnn::prim
