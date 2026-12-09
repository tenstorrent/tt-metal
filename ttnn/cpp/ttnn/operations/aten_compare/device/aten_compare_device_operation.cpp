// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_compare_device_operation.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_compare {

using namespace tt::tt_metal;

ttnn::Shape broadcast_output_shape(const ttnn::Shape& a, const std::optional<ttnn::Shape>& b) {
    const uint32_t a_rank = a.rank();
    const uint32_t b_rank = b.has_value() ? b->rank() : 0;
    const uint32_t rank = std::max(a_rank, b_rank);
    std::vector<uint32_t> out(rank, 1);
    for (uint32_t i = 0; i < rank; ++i) {
        uint32_t size = 1;
        const auto merge = [&](const ttnn::Shape& s, uint32_t s_rank) {
            if (i + s_rank < rank) {
                return true;
            }
            const uint32_t v = s[static_cast<int32_t>(i + s_rank - rank)];
            if (v == 1) {
                return true;
            }
            if (size != 1 && size != v) {
                return false;
            }
            size = v;
            return true;
        };
        if (!merge(a, a_rank) || (b.has_value() && !merge(*b, b_rank))) {
            throw std::invalid_argument(fmt::format(
                "aten_compare: shapes {} and {} do not broadcast", a, b.has_value() ? fmt::format("{}", *b) : "-"));
        }
        out[i] = size;
    }
    return ttnn::Shape(out);
}

void check_support(const AtenCompareParams& /*attrs*/, const AtenCompareInputs& t) {
    const bool tiled = t.a.layout() == Layout::TILE && (!t.b.has_value() || t.b->layout() == Layout::TILE);
    if (!tiled) {
        throw UnsupportedAxisValue("aten_compare: layout=Layout.ROW_MAJOR not in SUPPORTED [Layout.TILE]");
    }
}

AtenCompareDeviceOperation::program_factory_t AtenCompareDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenCompareProgramFactory{};
}

void AtenCompareDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_support(attrs, t);
    if (!t.output.has_value()) {
        return;
    }
    const TensorSpec expected = compute_output_specs(attrs, t);
    const TensorSpec& given = t.output->tensor_spec();
    TT_FATAL(
        given.logical_shape() == expected.logical_shape(),
        "aten_compare: output_tensor shape {} does not match {}",
        given.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        given.data_type() == expected.data_type(),
        "aten_compare: output_tensor dtype {} does not match {}",
        given.data_type(),
        expected.data_type());
    TT_FATAL(
        given.layout() == expected.layout(),
        "aten_compare: output_tensor layout {} does not match {}",
        given.layout(),
        expected.layout());
    TT_FATAL(
        given.memory_config() == expected.memory_config(),
        "aten_compare: output_tensor memory_config {} does not match {}",
        given.memory_config(),
        expected.memory_config());
    TT_FATAL(given == expected, "aten_compare: output_tensor spec {} does not match {}", given, expected);
    TT_FATAL(t.output->device() == t.a.device(), "aten_compare: output_tensor must be on a's device");
}

void AtenCompareDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {}

ttsl::hash::hash_t AtenCompareDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // number_bits / number_class are left out: override_runtime_arguments re-applies them to every core's
    // compute_rt::NUMBER_BITS / NUMBER_CLASS. Everything else is structural and hashed.
    auto hash = tt::tt_metal::operation::hash_operation<AtenCompareDeviceOperation>(
        attrs.op_code,
        attrs.compare_dtype,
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

AtenCompareDeviceOperation::spec_return_value_t AtenCompareDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const ttnn::Shape shape = broadcast_output_shape(
        t.a.logical_shape(), t.b.has_value() ? std::optional(t.b->logical_shape()) : std::nullopt);
    return TensorSpec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenCompareDeviceOperation::tensor_return_value_t AtenCompareDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.a.device());
}

}  // namespace ttnn::operations::aten_compare

namespace ttnn::prim {

Tensor aten_compare(
    const Tensor& a,
    const std::optional<Tensor>& b,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_compare::AtenCompareParams& params) {
    using OperationType = ttnn::operations::aten_compare::AtenCompareDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.a = a, .b = b, .output = output});
}

}  // namespace ttnn::prim
