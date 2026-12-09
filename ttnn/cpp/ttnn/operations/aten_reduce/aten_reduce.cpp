// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_reduce.hpp"

#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "device/aten_reduce_device_operation.hpp"

namespace ttnn {

namespace {

using operations::aten_reduce::AtenReduceParams;
using operations::aten_reduce::ReduceOp;
using operations::aten_reduce::SrcDtype;

constexpr std::array<std::pair<std::string_view, ReduceOp>, 11> kOps{{
    {"sum", ReduceOp::SUM},
    {"mean", ReduceOp::MEAN},
    {"prod", ReduceOp::PROD},
    {"amax", ReduceOp::AMAX},
    {"amin", ReduceOp::AMIN},
    {"max", ReduceOp::MAX},
    {"min", ReduceOp::MIN},
    {"argmax", ReduceOp::ARGMAX},
    {"argmin", ReduceOp::ARGMIN},
    {"all", ReduceOp::ALL},
    {"any", ReduceOp::ANY},
}};

constexpr std::array<std::pair<std::string_view, SrcDtype>, 8> kSrcs{{
    {"float32", SrcDtype::FLOAT32},
    {"bfloat16", SrcDtype::BFLOAT16},
    {"bool", SrcDtype::BOOL},
    {"int64", SrcDtype::INT64},
    {"int32", SrcDtype::INT32},
    {"int16", SrcDtype::INT16},
    {"int8", SrcDtype::INT8},
    {"uint8", SrcDtype::UINT8},
}};

constexpr std::string_view kOpsText =
    "('sum', 'mean', 'prod', 'amax', 'amin', 'max', 'min', 'argmax', 'argmin', 'all', 'any')";
constexpr std::string_view kSrcsText = "('float32', 'bfloat16', 'bool', 'int64', 'int32', 'int16', 'int8', 'uint8')";

// The holder dtype of each src name (bool in bfloat16, every integer in int32).
DataType holder_of(SrcDtype src) {
    switch (src) {
        case SrcDtype::FLOAT32: return DataType::FLOAT32;
        case SrcDtype::BFLOAT16:
        case SrcDtype::BOOL: return DataType::BFLOAT16;
        default: return DataType::INT32;
    }
}

std::optional<SrcDtype> holder_name(DataType dtype) {
    switch (dtype) {
        case DataType::FLOAT32: return SrcDtype::FLOAT32;
        case DataType::BFLOAT16: return SrcDtype::BFLOAT16;
        case DataType::INT32: return SrcDtype::INT32;
        default: return std::nullopt;
    }
}

bool is_integer_src(SrcDtype src) {
    return src == SrcDtype::INT64 || src == SrcDtype::INT32 || src == SrcDtype::INT16 || src == SrcDtype::INT8 ||
           src == SrcDtype::UINT8;
}

// The torch dtype name of a src (kSrcs' key).
std::string_view src_name(SrcDtype src) {
    const auto* it = std::find_if(kSrcs.begin(), kSrcs.end(), [&](const auto& e) { return e.second == src; });
    return it->first;
}

// dims as a list: None stays None; an int d is [d].
std::optional<std::vector<int32_t>> dims_list(const std::optional<std::variant<int32_t, std::vector<int32_t>>>& dims) {
    if (!dims.has_value()) {
        return std::nullopt;
    }
    if (const auto* d = std::get_if<int32_t>(&*dims)) {
        return std::vector<int32_t>{*d};
    }
    return std::get<std::vector<int32_t>>(*dims);
}

std::string dims_text(const std::optional<std::vector<int32_t>>& dims) {
    if (!dims.has_value()) {
        return "None";
    }
    std::string text = "(";
    for (size_t i = 0; i < dims->size(); ++i) {
        text += (i == 0 ? "" : ", ") + std::to_string((*dims)[i]);
    }
    return text + ")";
}

// torch's rule (_canonical_dims): None is every dim; -rank <= d < rank, each once; sorted.
std::vector<uint32_t> canonical_dims(uint32_t rank, const std::optional<std::vector<int32_t>>& dims) {
    std::vector<uint32_t> out;
    if (!dims.has_value()) {
        for (uint32_t d = 0; d < rank; ++d) {
            out.push_back(d);
        }
        return out;
    }
    if (dims->empty()) {
        throw std::invalid_argument("aten_reduce: dims is empty (the caller resolves torch's dim=[])");
    }
    const auto r = static_cast<int32_t>(rank);
    for (const int32_t d : *dims) {
        if (d < -r || d >= r) {
            throw std::invalid_argument(fmt::format("aten_reduce: dim {} out of range for a rank-{} x", d, rank));
        }
    }
    std::set<uint32_t> unique;
    for (const int32_t d : *dims) {
        unique.insert(static_cast<uint32_t>(((d % r) + r) % r));
    }
    if (unique.size() != dims->size()) {
        throw std::invalid_argument(fmt::format("aten_reduce: dims {} name a dim twice", dims_text(dims)));
    }
    out.assign(unique.begin(), unique.end());
    return out;
}

}  // namespace

std::variant<Tensor, std::tuple<Tensor, Tensor>> aten_reduce(
    const Tensor& x,
    const std::optional<std::variant<int32_t, std::vector<int32_t>>>& dims,
    const std::string& op,
    bool keepdim,
    const std::optional<std::string>& src,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    namespace ar = operations::aten_reduce;
    const std::optional<std::vector<int32_t>> listed_dims = dims_list(dims);
    // 1. op
    const auto* op_it = std::find_if(kOps.begin(), kOps.end(), [&](const auto& e) { return e.first == op; });
    if (op_it == kOps.end()) {
        throw std::invalid_argument(fmt::format("aten_reduce: op '{}' is not one of {}", op, kOpsText));
    }
    const ReduceOp reduce_op = op_it->second;
    // 2. src name
    std::optional<SrcDtype> src_dtype;
    if (src.has_value()) {
        const auto* it = std::find_if(kSrcs.begin(), kSrcs.end(), [&](const auto& e) { return e.first == *src; });
        if (it == kSrcs.end()) {
            throw std::invalid_argument(fmt::format("aten_reduce: src '{}' is not one of {}", *src, kSrcsText));
        }
        src_dtype = it->second;
    }
    // 3. x's holder
    if (!src_dtype.has_value()) {
        src_dtype = holder_name(x.dtype());
        if (!src_dtype.has_value()) {
            throw std::invalid_argument(
                fmt::format("aten_reduce: x dtype {} is not a holder (float32, bfloat16, int32)", x.dtype()));
        }
    } else if (x.dtype() != holder_of(*src_dtype)) {
        throw std::invalid_argument(
            fmt::format("aten_reduce: x dtype {} is not src {}'s holder {}", x.dtype(), *src, holder_of(*src_dtype)));
    }
    // 4. rank-0 / empty x
    const auto& shape = x.logical_shape();
    if (shape.rank() == 0) {
        throw std::invalid_argument("aten_reduce: x is rank 0 (pass a 0-dim tensor as shape [1])");
    }
    for (uint32_t i = 0; i < shape.rank(); ++i) {
        if (shape[i] == 0) {
            throw std::invalid_argument(fmt::format("aten_reduce: x shape {} has a dim of size 0", shape));
        }
    }
    // 5. dims
    std::vector<uint32_t> red = canonical_dims(shape.rank(), listed_dims);
    // 6. / 7. index-returning ops take one dim
    if ((reduce_op == ReduceOp::MAX || reduce_op == ReduceOp::MIN) && (!listed_dims.has_value() || red.size() != 1)) {
        throw std::invalid_argument(fmt::format(
            "aten_reduce: {} takes exactly one dim (values and indices), got {}", op, dims_text(listed_dims)));
    }
    if ((reduce_op == ReduceOp::ARGMAX || reduce_op == ReduceOp::ARGMIN) && listed_dims.has_value() && red.size() > 1) {
        throw std::invalid_argument(
            fmt::format("aten_reduce: {} takes one dim or None, got {}", op, dims_text(listed_dims)));
    }
    // 8. torch raises for these
    const bool integral = *src_dtype == SrcDtype::BOOL || is_integer_src(*src_dtype);
    if (reduce_op == ReduceOp::MEAN && integral) {
        throw std::invalid_argument(
            fmt::format("aten_reduce: mean of a {} x is undefined (torch raises)", src_name(*src_dtype)));
    }
    if ((reduce_op == ReduceOp::ARGMAX || reduce_op == ReduceOp::ARGMIN) && *src_dtype == SrcDtype::BOOL) {
        throw std::invalid_argument(fmt::format("aten_reduce: {} of a bool x is undefined (torch raises)", op));
    }
    // 9. placement
    if (x.memory_config().is_sharded()) {
        throw std::invalid_argument("aten_reduce: x must be interleaved, not sharded");
    }
    if (memory_config.has_value() && memory_config->is_sharded()) {
        throw std::invalid_argument("aten_reduce: memory_config must be interleaved, not sharded");
    }
    // 10. SUPPORTED (layout is the only axis a call can miss; EXCLUSIONS is empty)
    ar::check_support(x);

    const AtenReduceParams params{
        .op = reduce_op,
        .reduced_dims = std::move(red),
        .keepdim = keepdim,
        .src = *src_dtype,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };

    // The preallocated outputs, in return order: (values, indices) for max / min, else the one output.
    const bool with_values = ar::returns_values(reduce_op);
    const bool with_indices = ar::returns_indices(reduce_op);
    std::optional<Tensor> values_output;
    std::optional<Tensor> indices_output;
    if (output_tensor.has_value()) {
        TT_FATAL(
            !output_tensors.has_value(), "aten_reduce: output_tensor: pass output_tensor or output_tensors, not both");
        TT_FATAL(
            !(with_values && with_indices),
            "aten_reduce: output_tensor: {} returns (values, indices); pass output_tensors",
            op);
        if (with_values) {
            values_output = output_tensor;
        } else {
            indices_output = output_tensor;
        }
    }
    if (output_tensors.has_value()) {
        const size_t expected = (with_values ? 1 : 0) + (with_indices ? 1 : 0);
        TT_FATAL(
            output_tensors->size() == expected,
            "aten_reduce: output_tensor: {} takes {} preallocated output(s), got {}",
            op,
            expected,
            output_tensors->size());
        size_t i = 0;
        if (with_values) {
            values_output = (*output_tensors)[i++];
        }
        if (with_indices) {
            indices_output = (*output_tensors)[i];
        }
    }

    auto outputs = ttnn::prim::aten_reduce(x, values_output, indices_output, params);
    if (with_values && with_indices) {
        return std::make_tuple(
            std::move(*outputs[ar::output_slot::VALUES]), std::move(*outputs[ar::output_slot::INDICES]));
    }
    if (with_values) {
        return std::move(*outputs[ar::output_slot::VALUES]);
    }
    return std::move(*outputs[ar::output_slot::INDICES]);
}

}  // namespace ttnn
