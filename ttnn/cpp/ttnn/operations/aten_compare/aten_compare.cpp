// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_compare.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "device/aten_compare_device_operation.hpp"
#include "device/kernels/aten_compare_args.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn {

namespace {

using operations::aten_compare::AtenCompareParams;
using operations::aten_compare::CompareDtype;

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

uint32_t op_code_of(const std::string& op) {
    for (const auto& [name, code] : kOps) {
        if (name == op) {
            return code;
        }
    }
    throw std::invalid_argument(fmt::format(
        "aten_compare: op must be one of ['eq', 'ne', 'lt', 'le', 'gt', 'ge', 'logical_and', 'logical_or', "
        "'logical_xor'], got '{}'",
        op));
}

bool is_holder(DataType dtype) {
    return dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32 || dtype == DataType::INT32;
}

// aten_compare.py promote(): torch's type promotion over the holders.
CompareDtype promote(const Tensor& a, const std::optional<Tensor>& b, bool b_is_float_number) {
    const auto any = [&](DataType d) { return a.dtype() == d || (b.has_value() && b->dtype() == d); };
    if (any(DataType::FLOAT32)) {
        return CompareDtype::FLOAT32;
    }
    if (any(DataType::BFLOAT16)) {
        return CompareDtype::BFLOAT16;
    }
    return b_is_float_number ? CompareDtype::FLOAT32 : CompareDtype::INT32;
}

// float32 bits -> bfloat16 bits, nearest even (NaN stays NaN).
uint32_t bfloat16_bits(uint32_t f32_bits) {
    if ((f32_bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return ((f32_bits >> 16) | 0x0040u) & 0xFFFFu;
    }
    return ((f32_bits + 0x7FFFu + ((f32_bits >> 16) & 1u)) >> 16) & 0xFFFFu;
}

// A Python number's float32 pattern, rounded once to nearest even (bool: 1.0 / 0.0).
uint32_t float32_bits(const AtenCompareOperand& b) {
    if (const auto* d = std::get_if<double>(&b)) {
        if (std::isnan(*d)) {
            return 0x7FC00000u | (std::signbit(*d) ? 0x80000000u : 0u);
        }
        return std::bit_cast<uint32_t>(static_cast<float>(*d));
    }
    const int64_t v = std::holds_alternative<bool>(b) ? int64_t{std::get<bool>(b)} : std::get<int64_t>(b);
    return std::bit_cast<uint32_t>(static_cast<float>(v));
}

// aten_compare.py number_operand(): (bits, number_class) of the number b in the comparison dtype.
std::pair<uint32_t, uint32_t> number_operand(const AtenCompareOperand& b, CompareDtype dtype) {
    if (dtype == CompareDtype::INT32) {
        const int64_t v = std::holds_alternative<bool>(b) ? int64_t{std::get<bool>(b)} : std::get<int64_t>(b);
        if (v > std::numeric_limits<int32_t>::max()) {
            return {0u, ::aten_compare::NUMBER_ABOVE_ALL};
        }
        if (v < std::numeric_limits<int32_t>::min()) {
            return {0u, ::aten_compare::NUMBER_BELOW_ALL};
        }
        return {static_cast<uint32_t>(v), ::aten_compare::NUMBER_IN_RANGE};
    }
    uint32_t bits = float32_bits(b);
    if (dtype == CompareDtype::BFLOAT16) {
        bits = bfloat16_bits(bits) << 16;
    }
    return {bits, ::aten_compare::NUMBER_IN_RANGE};
}

void check_operand(const Tensor& t) {
    if (!is_holder(t.dtype())) {
        throw std::invalid_argument(fmt::format(
            "aten_compare: operand dtype {} is not a BFLOAT16 / FLOAT32 / INT32 holder",
            enchantum::to_string(t.dtype())));
    }
    if (!is_device_tensor(t)) {
        throw std::invalid_argument(
            "aten_compare: tensor operands must be on device (got a host-resident ttnn.Tensor)");
    }
}

}  // namespace

Tensor aten_compare(
    const Tensor& a,
    const AtenCompareOperand& b,
    const std::string& op,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    // aten_compare.py _check_contract, in its order (ValueError -> std::invalid_argument).
    const uint32_t op_code = op_code_of(op);
    const std::optional<Tensor> b_tensor =
        std::holds_alternative<Tensor>(b) ? std::optional<Tensor>(std::get<Tensor>(b)) : std::nullopt;
    check_operand(a);
    if (b_tensor.has_value()) {
        check_operand(*b_tensor);
    }
    const auto check_rank = [](const Tensor& t) {
        const uint32_t rank = t.logical_shape().rank();
        if (rank < 1 || rank > operations::aten_compare::kMaxRank) {
            throw std::invalid_argument(
                fmt::format("aten_compare: operand rank {} outside 1..{}", rank, operations::aten_compare::kMaxRank));
        }
    };
    check_rank(a);
    if (b_tensor.has_value()) {
        check_rank(*b_tensor);
    }
    // throws std::invalid_argument when the shapes do not broadcast
    (void)operations::aten_compare::broadcast_output_shape(
        a.logical_shape(), b_tensor.has_value() ? std::optional(b_tensor->logical_shape()) : std::nullopt);
    if (a.is_sharded() || (b_tensor.has_value() && b_tensor->is_sharded())) {
        throw std::invalid_argument("aten_compare: sharded operands are not accepted (interleaved only)");
    }
    if (memory_config.has_value() && memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument("aten_compare: a sharded output memory_config is not accepted (interleaved only)");
    }

    const CompareDtype compare_dtype = promote(a, b_tensor, std::holds_alternative<double>(b));
    AtenCompareParams params{
        .op_code = op_code,
        .compare_dtype = compare_dtype,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    if (!b_tensor.has_value()) {
        const auto [bits, number_class] = number_operand(b, compare_dtype);
        params.number_bits = bits;
        params.number_class = number_class;
    }
    // The registry gate (SUPPORTED), before the framework allocates the output.
    operations::aten_compare::check_support(params, {.a = a, .b = b_tensor, .output = output_tensor});
    return ttnn::prim::aten_compare(a, b_tensor, output_tensor, params);
}

}  // namespace ttnn
