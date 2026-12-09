// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_where.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>

#include "ttnn/tensor/tensor_utils.hpp"
#include "device/aten_where_device_operation.hpp"

namespace ttnn {

namespace {

using operations::aten_where::AtenWhereParams;
using operations::aten_where::Operand;
using operations::aten_where::ResultDtype;
using operations::aten_where::UnsupportedAxisValue;

constexpr double kF32Max = 3.4028234663852886e38;
constexpr std::array<const char*, 4> kDtypeNames{"float32", "bfloat16", "int32", "bool"};

[[noreturn]] void value_error(const std::string& message) { throw std::invalid_argument(message); }

bool is_cond_holder(DataType d) { return d == DataType::BFLOAT16 || d == DataType::FLOAT32 || d == DataType::INT32; }

ResultDtype holder_result(DataType d) {
    switch (d) {
        case DataType::FLOAT32: return ResultDtype::FLOAT32;
        case DataType::INT32: return ResultDtype::INT32;
        default: return ResultDtype::BFLOAT16;
    }
}

// torch's float -> bfloat16 (round to nearest even, NaN to 0x7FC0).
uint32_t bf16_bits(float f) {
    if (std::isnan(f)) {
        return 0x7FC0u;
    }
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
    return ((u + bias) >> 16) & 0xFFFFu;
}

std::string describe(const Operand& v) {
    if (const auto* b = std::get_if<bool>(&v)) {
        return *b ? "True" : "False";
    }
    if (const auto* i = std::get_if<int64_t>(&v)) {
        return fmt::format("{}", *i);
    }
    return fmt::format("{}", std::get<double>(v));
}

// number_bits: the number converted to the result dtype as torch converts a scalar (16-bit patterns low).
uint32_t number_bits(const Operand& v, ResultDtype result) {
    const bool is_bool = std::holds_alternative<bool>(v);
    const bool is_int = std::holds_alternative<int64_t>(v);
    const double dv = is_bool  ? (std::get<bool>(v) ? 1.0 : 0.0)
                      : is_int ? static_cast<double>(std::get<int64_t>(v))
                               : std::get<double>(v);
    auto as_float = [&]() -> float {
        if (is_bool) {
            return std::get<bool>(v) ? 1.0f : 0.0f;
        }
        if (is_int) {
            return static_cast<float>(std::get<int64_t>(v));
        }
        return static_cast<float>(std::get<double>(v));
    };
    switch (result) {
        case ResultDtype::FLOAT32: {
            if (!is_bool && std::isfinite(dv) && std::abs(dv) > kF32Max) {
                value_error(fmt::format("aten_where: {} does not fit float32", describe(v)));
            }
            return std::bit_cast<uint32_t>(as_float());
        }
        case ResultDtype::BFLOAT16: {
            const double d = std::get_if<double>(&v) != nullptr ? std::get<double>(v) : 0.0;
            // A finite double beyond float's range becomes +-inf, as torch's double -> float -> bfloat16.
            if (std::get_if<double>(&v) != nullptr && std::isfinite(d) && std::abs(d) > kF32Max) {
                return bf16_bits(
                    d > 0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
            }
            return bf16_bits(as_float());
        }
        case ResultDtype::INT32: {
            constexpr double lo = std::numeric_limits<int32_t>::min();
            constexpr double hi = std::numeric_limits<int32_t>::max();
            if (const auto* d = std::get_if<double>(&v)) {
                if (!std::isfinite(*d) || std::trunc(*d) < lo || std::trunc(*d) > hi) {
                    value_error(fmt::format("aten_where: {} does not fit int32", describe(v)));
                }
                return static_cast<uint32_t>(static_cast<int32_t>(std::trunc(*d)));
            }
            if (is_int) {
                const int64_t i = std::get<int64_t>(v);
                if (i < std::numeric_limits<int32_t>::min() || i > std::numeric_limits<int32_t>::max()) {
                    value_error(fmt::format("aten_where: {} does not fit int32", describe(v)));
                }
                return static_cast<uint32_t>(static_cast<int32_t>(i));
            }
            return std::get<bool>(v) ? 1u : 0u;
        }
        case ResultDtype::BOOL: {
            const bool truth = std::isnan(dv) || dv != 0.0;
            return truth ? 0x3F80u : 0u;
        }
    }
    return 0u;
}

// number_word: the DEST word compute stores so the packer emits these bits.
uint32_t number_word(uint32_t bits, DataType value_holder, bool fp32_dest_acc_en) {
    if (value_holder == DataType::FLOAT32 || value_holder == DataType::INT32 || !fp32_dest_acc_en) {
        return bits;
    }
    const uint32_t v = bits & 0xFFFFu;
    return ((v & 0x8000u) | ((v & 0xFFu) << 7) | ((v >> 8) & 0x7Fu)) << 16;
}

// _kind == "none": the operand, left-padded with ones, has the output's shape.
bool reaches_as_is(const std::vector<uint32_t>& shape, const std::vector<uint32_t>& out) {
    if (shape.size() > out.size()) {
        return false;
    }
    const size_t pad = out.size() - shape.size();
    for (size_t i = 0; i < out.size(); ++i) {
        if ((i < pad ? 1u : shape[i - pad]) != out[i]) {
            return false;
        }
    }
    return true;
}

const char* layout_name(Layout layout) { return layout == Layout::TILE ? "Layout.TILE" : "Layout.ROW_MAJOR"; }

}  // namespace

Tensor aten_where(
    const Tensor& cond,
    const Operand& a,
    const Operand& b,
    const std::optional<std::string>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    // ---- _contract (ValueError), in the Python's order ----
    std::optional<ResultDtype> requested;
    if (dtype.has_value()) {
        for (size_t i = 0; i < kDtypeNames.size(); ++i) {
            if (*dtype == kDtypeNames[i]) {
                requested = static_cast<ResultDtype>(i);
            }
        }
        if (!requested.has_value()) {
            value_error(fmt::format(
                "aten_where: dtype '{}' is not one of ('float32', 'bfloat16', 'int32', 'bool') or None", *dtype));
        }
    }
    if (!is_cond_holder(cond.dtype())) {
        value_error(fmt::format("aten_where: cond dtype {} is not bfloat16, float32 or int32", cond.dtype()));
    }
    const std::optional<Tensor> a_tensor =
        std::holds_alternative<Tensor>(a) ? std::optional<Tensor>(std::get<Tensor>(a)) : std::nullopt;
    const std::optional<Tensor> b_tensor =
        std::holds_alternative<Tensor>(b) ? std::optional<Tensor>(std::get<Tensor>(b)) : std::nullopt;
    std::vector<const Tensor*> tensors;
    for (const auto* t : {&a_tensor, &b_tensor}) {
        if (t->has_value()) {
            tensors.push_back(&**t);
        }
    }
    if (tensors.empty() && !requested.has_value()) {
        value_error("aten_where: a and b are both numbers; dtype is required");
    }
    ResultDtype result{};
    if (!requested.has_value()) {
        if (!is_cond_holder(tensors[0]->dtype())) {
            value_error(fmt::format("aten_where: tensor operand dtype {} holds no result dtype", tensors[0]->dtype()));
        }
        result = holder_result(tensors[0]->dtype());
    } else {
        result = *requested;
    }
    if (tensors.size() == 2 && tensors[0]->dtype() != tensors[1]->dtype()) {
        value_error(fmt::format(
            "aten_where: a and b have different dtypes ({}, {})", tensors[0]->dtype(), tensors[1]->dtype()));
    }
    const DataType holder = operations::aten_where::holder_dtype(result);
    for (const Tensor* t : tensors) {
        if (t->dtype() != holder) {
            value_error(fmt::format(
                "aten_where: a {} tensor operand cannot hold a {} result",
                t->dtype(),
                kDtypeNames[static_cast<size_t>(result)]));
        }
    }
    std::vector<const Tensor*> all_tensors{&cond};
    all_tensors.insert(all_tensors.end(), tensors.begin(), tensors.end());
    for (const Tensor* t : all_tensors) {
        if (!is_device_tensor(*t)) {
            value_error("aten_where: every tensor operand must be on device");
        }
    }
    auto* device = cond.device();
    for (const Tensor* t : tensors) {
        if (t->device() != device && t->device()->id() != device->id()) {
            value_error("aten_where: tensor operands are on different devices");
        }
    }
    const std::vector<uint32_t> cond_shape = operations::aten_where::where_dims(cond);
    std::vector<std::vector<uint32_t>> shapes{cond_shape};
    for (const Tensor* t : tensors) {
        shapes.push_back(operations::aten_where::where_dims(*t));
    }
    const std::vector<uint32_t> out_shape = operations::aten_where::where_broadcast_shape(shapes);
    std::optional<uint32_t> bits_a;
    std::optional<uint32_t> bits_b;
    if (!a_tensor.has_value()) {
        bits_a = number_bits(a, result);
    }
    if (!b_tensor.has_value()) {
        bits_b = number_bits(b, result);
    }
    for (const Tensor* t : all_tensors) {
        if (t->memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
            value_error("aten_where: sharded operands are not accepted (interleaved only)");
        }
    }
    if (memory_config.has_value() && memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        value_error("aten_where: the output memory_config must be interleaved");
    }

    // ---- the support gate (UnsupportedAxisValue), SUPPORTED's axis order ----
    TT_FATAL(!out_shape.empty(), "aten_where: rank-0 operands are not supported");
    for (const Tensor* t : all_tensors) {
        if (t->layout() != Layout::TILE) {
            throw UnsupportedAxisValue(
                fmt::format("aten_where: layout={} not in SUPPORTED [Layout.TILE]", layout_name(t->layout())));
        }
    }
    bool operand_shape = false;
    for (const auto& s : shapes) {
        operand_shape = operand_shape || reaches_as_is(s, out_shape);
    }
    for (const auto& s : shapes) {
        TT_FATAL(!s.empty() || reaches_as_is(s, out_shape), "aten_where: rank-0 operands are not supported");
    }
    if (!operand_shape) {
        throw UnsupportedAxisValue("aten_where: output='outer' not in SUPPORTED ['operand_shape']");
    }

    const bool fp32_dest_acc_en = operations::aten_where::compute_path(cond.dtype(), holder).fp32_dest_acc_en;
    AtenWhereParams params{
        .result_dtype = result,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
        .word_a =
            bits_a.has_value() ? std::optional<uint32_t>(number_word(*bits_a, holder, fp32_dest_acc_en)) : std::nullopt,
        .word_b =
            bits_b.has_value() ? std::optional<uint32_t>(number_word(*bits_b, holder, fp32_dest_acc_en)) : std::nullopt,
    };
    return ttnn::prim::aten_where(cond, a_tensor, b_tensor, output_tensor, params);
}

}  // namespace ttnn
