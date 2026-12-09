// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_where.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "ttnn/tensor/tensor_utils.hpp"
#include "device/aten_where_device_operation.hpp"

namespace ttnn {

namespace {

using operations::aten_where::AtenWhereParams;
using operations::aten_where::CondArgument;
using operations::aten_where::DtypeArgument;
using operations::aten_where::ForeignArgument;
using operations::aten_where::Operand;
using operations::aten_where::OutOfRangeInt;
using operations::aten_where::ResultDtype;
using operations::aten_where::UnsupportedAxisValue;

constexpr double kF32Max = 3.4028234663852886e38;
constexpr std::array<const char*, 4> kDtypeNames{"float32", "bfloat16", "int32", "bool"};

[[noreturn]] void value_error(const std::string& message) { throw std::invalid_argument(message); }

const char* result_name(ResultDtype result) { return kDtypeNames[static_cast<size_t>(result)]; }

bool is_cond_holder(DataType d) { return d == DataType::BFLOAT16 || d == DataType::FLOAT32 || d == DataType::INT32; }

ResultDtype holder_result(DataType d) {
    switch (d) {
        case DataType::FLOAT32: return ResultDtype::FLOAT32;
        case DataType::INT32: return ResultDtype::INT32;
        default: return ResultDtype::BFLOAT16;
    }
}

// _contract's first check: dtype is None or one of DTYPE_NAMES (a str).
std::optional<ResultDtype> requested_dtype(const std::optional<DtypeArgument>& dtype) {
    if (!dtype.has_value()) {
        return std::nullopt;
    }
    const auto* name = std::get_if<std::string>(&*dtype);
    for (size_t i = 0; name != nullptr && i < kDtypeNames.size(); ++i) {
        if (*name == kDtypeNames[i]) {
            return static_cast<ResultDtype>(i);
        }
    }
    value_error(fmt::format(
        "aten_where: dtype {} is not one of ('float32', 'bfloat16', 'int32', 'bool') or None",
        name != nullptr ? fmt::format("'{}'", *name) : std::get<ForeignArgument>(*dtype).repr));
}

// _contract's cond type check: a ttnn.Tensor.
const Tensor& cond_tensor(const CondArgument& cond) {
    if (const auto* foreign = std::get_if<ForeignArgument>(&cond)) {
        value_error(fmt::format("aten_where: cond must be a ttnn.Tensor, got {}", foreign->type_name));
    }
    return std::get<Tensor>(cond);
}

// _contract's a / b type check: a ttnn.Tensor or an exact Python bool / int / float (an int torch takes no scalar
// of, OutOfRangeInt, is still an int here: number_bits refuses it later, where the Python did).
void check_value_type(const char* name, const Operand& v) {
    if (const auto* foreign = std::get_if<ForeignArgument>(&v)) {
        value_error(fmt::format(
            "aten_where: {} must be a ttnn.Tensor or a Python bool/int/float, got {}", name, foreign->type_name));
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

// A number operand (bool, int64, uint64 or double) as a double, and as torch converts it to float.
double as_double(const Operand& v) {
    if (const auto* b = std::get_if<bool>(&v)) {
        return *b ? 1.0 : 0.0;
    }
    if (const auto* i = std::get_if<int64_t>(&v)) {
        return static_cast<double>(*i);
    }
    if (const auto* u = std::get_if<uint64_t>(&v)) {
        return static_cast<double>(*u);
    }
    return std::get<double>(v);
}

float as_float(const Operand& v) {
    if (const auto* b = std::get_if<bool>(&v)) {
        return *b ? 1.0f : 0.0f;
    }
    if (const auto* i = std::get_if<int64_t>(&v)) {
        return static_cast<float>(*i);
    }
    if (const auto* u = std::get_if<uint64_t>(&v)) {
        return static_cast<float>(*u);
    }
    return static_cast<float>(std::get<double>(v));
}

std::string describe(const Operand& v) {
    if (const auto* b = std::get_if<bool>(&v)) {
        return *b ? "True" : "False";
    }
    if (const auto* i = std::get_if<int64_t>(&v)) {
        return fmt::format("{}", *i);
    }
    if (const auto* u = std::get_if<uint64_t>(&v)) {
        return fmt::format("{}", *u);
    }
    return fmt::format("{}", std::get<double>(v));
}

// number_bits: the number converted to the result dtype as torch converts a scalar (16-bit patterns low).
uint32_t number_bits(const Operand& v, ResultDtype result) {
    if (const auto* big = std::get_if<OutOfRangeInt>(&v)) {
        // torch takes an int scalar only as an int64 or a uint64 (the Python's OverflowError, raised as ValueError).
        value_error(fmt::format("aten_where: number {} cannot be converted to {}", big->repr, result_name(result)));
    }
    const bool is_bool = std::holds_alternative<bool>(v);
    const double dv = as_double(v);
    switch (result) {
        case ResultDtype::FLOAT32: {
            if (!is_bool && std::isfinite(dv) && std::abs(dv) > kF32Max) {
                value_error(fmt::format("aten_where: {} does not fit float32", describe(v)));
            }
            return std::bit_cast<uint32_t>(as_float(v));
        }
        case ResultDtype::BFLOAT16: {
            // A finite double beyond float's range becomes +-inf, as torch's double -> float -> bfloat16.
            if (std::holds_alternative<double>(v) && std::isfinite(dv) && std::abs(dv) > kF32Max) {
                return bf16_bits(
                    dv > 0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
            }
            return bf16_bits(as_float(v));
        }
        case ResultDtype::INT32: {
            if (is_bool) {
                return std::get<bool>(v) ? 1u : 0u;
            }
            constexpr double lo = std::numeric_limits<int32_t>::min();
            constexpr double hi = std::numeric_limits<int32_t>::max();
            // The Python refuses a non-finite float or one whose trunc leaves int32; torch's masked_fill then refuses
            // one past either bound before truncating (2147483647.9): together, any float outside [lo, hi].
            if (!std::isfinite(dv) || dv < lo || dv > hi) {
                value_error(fmt::format("aten_where: {} does not fit int32", describe(v)));
            }
            if (const auto* i = std::get_if<int64_t>(&v)) {
                return static_cast<uint32_t>(static_cast<int32_t>(*i));
            }
            if (const auto* u = std::get_if<uint64_t>(&v)) {
                return static_cast<uint32_t>(*u);
            }
            return static_cast<uint32_t>(static_cast<int32_t>(std::trunc(dv)));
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
    const CondArgument& cond,
    const Operand& a,
    const Operand& b,
    const std::optional<DtypeArgument>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    // ---- _contract (ValueError), in the Python's order ----
    const std::optional<ResultDtype> requested = requested_dtype(dtype);
    const Tensor& condition = cond_tensor(cond);
    if (!is_cond_holder(condition.dtype())) {
        value_error(fmt::format("aten_where: cond dtype {} is not bfloat16, float32 or int32", condition.dtype()));
    }
    check_value_type("a", a);
    check_value_type("b", b);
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
                "aten_where: a {} tensor operand cannot hold a {} result", t->dtype(), result_name(result)));
        }
    }
    std::vector<const Tensor*> all_tensors{&condition};
    all_tensors.insert(all_tensors.end(), tensors.begin(), tensors.end());
    for (const Tensor* t : all_tensors) {
        if (!is_device_tensor(*t)) {
            value_error("aten_where: every tensor operand must be on device");
        }
    }
    auto* device = condition.device();
    for (const Tensor* t : tensors) {
        if (t->device() != device && t->device()->id() != device->id()) {
            value_error("aten_where: tensor operands are on different devices");
        }
    }
    const std::vector<uint32_t> cond_shape = operations::aten_where::where_dims(condition);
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

    // ---- _tag: the taggers index the last two dims (the Python's IndexError on a rank-0 output, or on a rank-0
    // operand that does not reach the output as is), before the support gate ----
    TT_FATAL(!out_shape.empty(), "aten_where: rank-0 operands are not supported");
    for (const auto& s : shapes) {
        TT_FATAL(!s.empty() || reaches_as_is(s, out_shape), "aten_where: rank-0 operands are not supported");
    }

    // ---- the support gate (UnsupportedAxisValue), SUPPORTED's axis order ----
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
    if (!operand_shape) {
        throw UnsupportedAxisValue("aten_where: output='outer' not in SUPPORTED ['operand_shape']");
    }

    const bool fp32_dest_acc_en = operations::aten_where::compute_path(condition.dtype(), holder).fp32_dest_acc_en;
    AtenWhereParams params{
        .result_dtype = result,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
        .word_a =
            bits_a.has_value() ? std::optional<uint32_t>(number_word(*bits_a, holder, fp32_dest_acc_en)) : std::nullopt,
        .word_b =
            bits_b.has_value() ? std::optional<uint32_t>(number_word(*bits_b, holder, fp32_dest_acc_en)) : std::nullopt,
    };
    return ttnn::prim::aten_where(condition, a_tensor, b_tensor, output_tensor, params);
}

}  // namespace ttnn
