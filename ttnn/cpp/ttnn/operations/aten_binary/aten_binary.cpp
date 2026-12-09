// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_binary.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>

#include "device/aten_binary_device_operation.hpp"
#include "device/aten_binary_planner.hpp"

namespace ttnn {

namespace {

using operations::aten_binary::AtenBinaryParams;
using operations::aten_binary::BinaryOp;

constexpr int64_t kInt32Min = INT32_MIN;
constexpr int64_t kInt32Max = INT32_MAX;
// Largest finite value per float dtype (torch's alpha overflow check).
constexpr double kFloat32Max = 3.4028234663852886e38;
constexpr double kBfloat16Max = 3.3895313892515355e38;

BinaryOp parse_op(const std::string& op) {
    constexpr std::array<std::pair<std::string_view, BinaryOp>, 4> ops{{
        {"add", BinaryOp::ADD},
        {"sub", BinaryOp::SUB},
        {"mul", BinaryOp::MUL},
        {"div", BinaryOp::DIV},
    }};
    for (const auto& [name, value] : ops) {
        if (op == name) {
            return value;
        }
    }
    throw std::invalid_argument(
        fmt::format("aten_binary: op must be one of ('add', 'sub', 'mul', 'div'), got '{}'", op));
}

operations::aten_binary::planner::Dims dims_of(const ttnn::Shape& shape) {
    operations::aten_binary::planner::Dims dims;
    dims.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        dims.push_back(shape[static_cast<int32_t>(i)]);
    }
    return dims;
}

bool alpha_is_one(const std::variant<int64_t, double>& alpha) {
    return std::holds_alternative<int64_t>(alpha) ? std::get<int64_t>(alpha) == 1 : std::get<double>(alpha) == 1.0;
}

double as_double(const std::variant<int64_t, double>& v) {
    return std::holds_alternative<int64_t>(v) ? static_cast<double>(std::get<int64_t>(v)) : std::get<double>(v);
}

double number_as_double(const std::variant<Tensor, int64_t, double>& b) {
    return std::holds_alternative<int64_t>(b) ? static_cast<double>(std::get<int64_t>(b)) : std::get<double>(b);
}

// IEEE float32 bits of a double (round to nearest even; out of range -> +-inf).
uint32_t float32_bits(double value) { return std::bit_cast<uint32_t>(static_cast<float>(value)); }

// float32 bits rounded to nearest-even bfloat16; inf / nan unchanged.
uint32_t round_bits_to_bf16(uint32_t bits) {
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return bits;
    }
    return ((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16) << 16;
}

// _check_contract: calls torch itself would reject (ValueError).
void check_contract(
    const Tensor& a,
    const std::variant<Tensor, int64_t, double>& b,
    BinaryOp op,
    const std::variant<int64_t, double>& alpha) {
    const auto& a_shape = a.logical_shape();
    if (a_shape.rank() < 1) {
        throw std::invalid_argument("aten_binary: a must have rank >= 1");
    }
    const DataType dtype = a.dtype();
    if (std::holds_alternative<Tensor>(b)) {
        const Tensor& bt = std::get<Tensor>(b);
        if (bt.dtype() != dtype) {
            throw std::invalid_argument(
                fmt::format("aten_binary: b.dtype {} != a.dtype {} (cast first)", bt.dtype(), dtype));
        }
        if (bt.layout() != a.layout()) {
            throw std::invalid_argument(
                fmt::format("aten_binary: b.layout {} != a.layout {}", bt.layout(), a.layout()));
        }
        if (bt.device() != a.device()) {
            throw std::invalid_argument("aten_binary: a and b must be on the same device");
        }
        const auto& b_shape = bt.logical_shape();
        if (b_shape.rank() > a_shape.rank()) {
            throw std::invalid_argument(
                fmt::format("aten_binary: b's rank {} exceeds a's rank {}", b_shape.rank(), a_shape.rank()));
        }
        const auto a_dims = dims_of(a_shape);
        const auto padded = operations::aten_binary::planner::pad_b_shape(a_dims, dims_of(b_shape));
        for (size_t i = 0; i < a_dims.size(); ++i) {
            if (padded[i] != a_dims[i] && padded[i] != 1) {
                throw std::invalid_argument(
                    fmt::format("aten_binary: b of shape {} is not broadcastable to a's shape {}", b_shape, a_shape));
            }
        }
    } else if (dtype == DataType::INT32) {
        if (!std::holds_alternative<int64_t>(b)) {
            throw std::invalid_argument(
                fmt::format("aten_binary: int32 needs an integral Python b, got {}", std::get<double>(b)));
        }
        const int64_t bv = std::get<int64_t>(b);
        if (bv < kInt32Min || bv > kInt32Max) {
            throw std::invalid_argument(fmt::format("aten_binary: Python b {} is outside the int32 range", bv));
        }
    }

    const bool one = alpha_is_one(alpha);
    if (!one && (op == BinaryOp::MUL || op == BinaryOp::DIV)) {
        throw std::invalid_argument(fmt::format(
            "aten_binary: alpha is only defined for add/sub, got alpha={} with op='{}'",
            as_double(alpha),
            op == BinaryOp::MUL ? "mul" : "div"));
    }
    if (dtype == DataType::INT32) {
        if (op == BinaryOp::DIV) {
            throw std::invalid_argument("aten_binary: int32 div is true division (float result); cast to float first");
        }
        if (!std::holds_alternative<int64_t>(alpha)) {
            throw std::invalid_argument(
                fmt::format("aten_binary: int32 needs an integral alpha, got {}", std::get<double>(alpha)));
        }
        const int64_t av = std::get<int64_t>(alpha);
        if (av < kInt32Min || av > kInt32Max) {
            throw std::invalid_argument(fmt::format("aten_binary: alpha {} is outside the int32 range", av));
        }
        if (op == BinaryOp::SUB && av == kInt32Min) {
            throw std::invalid_argument("aten_binary: int32 sub with alpha = -2^31 overflows -alpha (torch raises)");
        }
    } else if (!one && (dtype == DataType::FLOAT32 || dtype == DataType::BFLOAT16)) {
        const double max = dtype == DataType::FLOAT32 ? kFloat32Max : kBfloat16Max;
        const double alpha_f = as_double(alpha);
        if (std::isfinite(alpha_f) && std::abs(alpha_f) > max) {
            throw std::invalid_argument(
                fmt::format("aten_binary: alpha {} overflows {} (torch raises)", alpha_f, dtype));
        }
    }
}

// alpha_eff_word: alpha folded with sub's sign, as the compute kernel's 32-bit word.
uint32_t alpha_eff_word(DataType dtype, BinaryOp op, const std::variant<int64_t, double>& alpha) {
    if (dtype == DataType::INT32) {
        const int64_t av = std::get<int64_t>(alpha);  // int32 range, checked by check_contract
        return static_cast<uint32_t>(op == BinaryOp::SUB ? -av : av);
    }
    const double eff = op == BinaryOp::SUB ? -as_double(alpha) : as_double(alpha);
    const uint32_t bits = float32_bits(eff);
    return dtype == DataType::BFLOAT16 ? round_bits_to_bf16(bits) : bits;
}

// scalar_b_word: a Python-number b as the compute kernel's 32-bit word (int32 folds alpha in).
uint32_t scalar_b_word(
    DataType dtype,
    BinaryOp op,
    const std::variant<Tensor, int64_t, double>& b,
    const std::variant<int64_t, double>& alpha) {
    if (dtype == DataType::INT32) {
        return static_cast<uint32_t>(std::get<int64_t>(alpha) * std::get<int64_t>(b));
    }
    const uint32_t bits = float32_bits(number_as_double(b));
    return (dtype == DataType::BFLOAT16 && (op == BinaryOp::ADD || op == BinaryOp::SUB)) ? round_bits_to_bf16(bits)
                                                                                         : bits;
}

}  // namespace

Tensor aten_binary(
    const Tensor& a,
    const std::variant<Tensor, int64_t, double>& b,
    const std::string& op,
    const std::variant<int64_t, double>& alpha,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    const BinaryOp bop = parse_op(op);
    check_contract(a, b, bop, alpha);

    const bool b_is_tensor = std::holds_alternative<Tensor>(b);
    const DataType dtype = a.dtype();
    const bool has_alpha = !alpha_is_one(alpha) && !(dtype == DataType::INT32 && !b_is_tensor);
    const AtenBinaryParams params{
        .op = bop,
        .has_alpha = has_alpha,
        // Per-call words: out of the program hash, rewritten by override_runtime_arguments on every hit.
        .alpha_word = has_alpha ? alpha_eff_word(dtype, bop, alpha) : 0u,
        .b_word = b_is_tensor ? 0u : scalar_b_word(dtype, bop, b, alpha),
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    const std::optional<Tensor> b_tensor = b_is_tensor ? std::optional<Tensor>(std::get<Tensor>(b)) : std::nullopt;
    // Refused before the framework allocates the output.
    operations::aten_binary::check_support(params, {.a = a, .b = b_tensor, .output = output_tensor});
    return ttnn::prim::aten_binary(a, b_tensor, output_tensor, params);
}

}  // namespace ttnn
