// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_where_device_operation.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

#include <fmt/format.h>

namespace ttnn::operations::aten_where {

using namespace tt::tt_metal;

std::vector<uint32_t> where_dims(const Tensor& t) {
    const auto& shape = t.logical_shape();
    std::vector<uint32_t> dims(shape.rank());
    for (size_t i = 0; i < dims.size(); ++i) {
        dims[i] = shape[static_cast<int32_t>(i)];
    }
    return dims;
}

std::vector<uint32_t> where_broadcast_shape(const std::vector<std::vector<uint32_t>>& shapes) {
    size_t rank = 0;
    for (const auto& s : shapes) {
        rank = std::max(rank, s.size());
    }
    std::vector<uint32_t> out(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        std::set<uint32_t> sizes;
        for (const auto& s : shapes) {
            if (i + s.size() >= rank) {
                const uint32_t size = s[i + s.size() - rank];
                if (size != 1) {
                    sizes.insert(size);
                }
            }
        }
        if (sizes.size() > 1) {
            throw std::invalid_argument("aten_where: operand shapes do not broadcast");
        }
        if (!sizes.empty()) {
            out[i] = *sizes.begin();
        }
    }
    return out;
}

namespace {

void validate_output_tensor(const AtenWhereParams& attrs, const AtenWhereInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Tensor& output = *t.output;
    const TensorSpec expected = AtenWhereDeviceOperation::compute_output_specs(attrs, t);
    TT_FATAL(
        output.logical_shape() == expected.logical_shape(),
        "aten_where: output_tensor shape {} does not match {}",
        output.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        output.dtype() == expected.data_type(),
        "aten_where: output_tensor dtype {} does not match {}",
        output.dtype(),
        expected.data_type());
    TT_FATAL(
        output.layout() == expected.layout(),
        "aten_where: output_tensor layout {} does not match {}",
        output.layout(),
        expected.layout());
    TT_FATAL(
        output.memory_config() == expected.memory_config(),
        "aten_where: output_tensor memory_config {} does not match {}",
        output.memory_config(),
        expected.memory_config());
    TT_FATAL(
        output.tensor_spec() == expected,
        "aten_where: output_tensor spec {} does not match {}",
        output.tensor_spec(),
        expected);
    TT_FATAL(output.device() == t.cond.device(), "aten_where: output_tensor must be on cond's device");
    // In place is refused: broadcast operands are read by many cores while others write the output, and the
    // split reader reads a stream operand's next block ahead of this block's writes.
    const Buffer* out_buffer = output.buffer();
    for (const auto* operand : {&t.cond, t.a.has_value() ? &*t.a : nullptr, t.b.has_value() ? &*t.b : nullptr}) {
        if (operand == nullptr) {
            continue;
        }
        const Buffer* in_buffer = operand->buffer();
        TT_FATAL(
            in_buffer->buffer_type() != out_buffer->buffer_type() ||
                in_buffer->address() != out_buffer->address(),  // smuggled-rta-ok: aliasing check, not an arg
            "aten_where: output_tensor shares memory with an input (in place is not supported)");
    }
}

}  // namespace

AtenWhereDeviceOperation::program_factory_t AtenWhereDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenWhereProgramFactory{};
}

void AtenWhereDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(attrs.word_a.has_value() != t.a.has_value(), "aten_where: a must be a tensor or a number");
    TT_FATAL(attrs.word_b.has_value() != t.b.has_value(), "aten_where: b must be a tensor or a number");
    validate_output_tensor(attrs, t);
}

void AtenWhereDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    validate_output_tensor(attrs, t);
}

ttsl::hash::hash_t AtenWhereDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // word_a / word_b values are left out: the factory's override_runtime_arguments re-applies them (compute
    // common WORD_A / WORD_B). Their presence, and every spec, is structural.
    auto hash = tt::tt_metal::operation::hash_operation<AtenWhereDeviceOperation>(
        attrs.result_dtype,
        attrs.output_memory_config,
        attrs.word_a.has_value(),
        attrs.word_b.has_value(),
        t.cond.tensor_spec());
    if (t.a.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.a->tensor_spec());
    }
    if (t.b.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.b->tensor_spec());
    }
    return hash;
}

AtenWhereDeviceOperation::spec_return_value_t AtenWhereDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    std::vector<std::vector<uint32_t>> shapes{where_dims(t.cond)};
    if (t.a.has_value()) {
        shapes.push_back(where_dims(*t.a));
    }
    if (t.b.has_value()) {
        shapes.push_back(where_dims(*t.b));
    }
    const std::vector<uint32_t> out = where_broadcast_shape(shapes);
    return TensorSpec(
        ttnn::Shape(out),
        TensorLayout(holder_dtype(attrs.result_dtype), PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenWhereDeviceOperation::tensor_return_value_t AtenWhereDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.cond.device());
}

}  // namespace ttnn::operations::aten_where

namespace ttnn::prim {

Tensor aten_where(
    const Tensor& cond,
    const std::optional<Tensor>& a,
    const std::optional<Tensor>& b,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_where::AtenWhereParams& params) {
    using OperationType = ttnn::operations::aten_where::AtenWhereDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.cond = cond, .a = a, .b = b, .output = output});
}

}  // namespace ttnn::prim
