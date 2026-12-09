// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_compare_device_operation.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "kernels/aten_compare_args.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_compare {

using namespace tt::tt_metal;

namespace {

// aten_compare.py OPS, in its order, with each op's compute op code.
constexpr std::array<std::pair<std::string_view, uint32_t>, 9> kOps{{
    {"eq", ::aten_compare::CMP_EQ},
    {"ne", ::aten_compare::CMP_NE},
    {"lt", ::aten_compare::CMP_LT},
    {"le", ::aten_compare::CMP_LE},
    {"gt", ::aten_compare::CMP_GT},
    {"ge", ::aten_compare::CMP_GE},
    {"logical_and", ::aten_compare::LOGICAL_AND},
    {"logical_or", ::aten_compare::LOGICAL_OR},
    {"logical_xor", ::aten_compare::LOGICAL_XOR},
}};

}  // namespace

std::optional<uint32_t> find_op_code(std::string_view op) {
    for (const auto& [name, code] : kOps) {
        if (name == op) {
            return code;
        }
    }
    return std::nullopt;
}

void refuse_op(std::string_view shown) {
    throw std::invalid_argument(fmt::format(
        "aten_compare: op must be one of ['eq', 'ne', 'lt', 'le', 'gt', 'ge', 'logical_and', 'logical_or', "
        "'logical_xor'], got {}",
        shown));
}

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

namespace {

// A preallocated output must have exactly the spec the op would allocate, on a's device. Checked on every call: the
// output is not in the program key (the program does not depend on who allocated it).
void validate_output(const AtenCompareParams& attrs, const AtenCompareInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const TensorSpec expected = AtenCompareDeviceOperation::compute_output_specs(attrs, t);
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

}  // namespace

void AtenCompareDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_support(attrs, t);
    validate_output(attrs, t);
}

void AtenCompareDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    validate_output(attrs, t);
}

ttsl::hash::hash_t AtenCompareDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // Left out: number_bits / number_class, which override_runtime_arguments re-applies to the compute kernel's
    // common NUMBER_BITS / NUMBER_CLASS, and the preallocated output, whose spec the hit validator checks against
    // the one this key fixes and whose address the override re-applies. Everything else is structural and hashed.
    auto hash = tt::tt_metal::operation::hash_operation<AtenCompareDeviceOperation>(
        attrs.op_code, attrs.compare_dtype, attrs.output_memory_config, t.a.tensor_spec(), t.b.has_value());
    if (t.b.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.b->tensor_spec());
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
