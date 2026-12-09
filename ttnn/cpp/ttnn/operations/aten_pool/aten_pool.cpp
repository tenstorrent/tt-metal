// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_pool.hpp"

#include <stdexcept>
#include <string_view>

#include <string>

#include <fmt/format.h>

#include "device/aten_pool_device_operation.hpp"

namespace ttnn {

namespace {

using operations::aten_pool::AtenPoolParams;
using operations::aten_pool::PoolMode;

[[noreturn]] void value_error(const std::string& message) { throw std::invalid_argument(message); }

// The values joined by ", " (fmt::join needs <fmt/ranges.h>, whose vector formatter clashes with tt_stl's).
template <typename Values>
std::string join_values(const Values& values) {
    std::string text;
    for (const auto& v : values) {
        text += text.empty() ? fmt::format("{}", v) : fmt::format(", {}", v);
    }
    return text;
}

std::string seq(const std::vector<int64_t>& v) { return fmt::format("({})", join_values(v)); }

std::vector<uint32_t> to_u32(const std::vector<int64_t>& v) { return {v.begin(), v.end()}; }

// Python's `_out_size(n, k, s, p, d, ceil_mode) >= 1` on the caller's int64 values. Python's ints are unbounded, so the
// sum is taken in 128 bits: in int64, d (k - 1) and n + 2 p overflow on values the caster takes. The size is
// (n + 2 p - d (k - 1) - 1 [+ s - 1 in ceil mode]) // s + 1 with s >= 1, at least 1 exactly when that numerator is
// >= 0; ceil mode's correction ((o - 1) s >= n + p: o - 1) never takes a size of 1 to 0, as n >= 1 and p >= 0.
bool has_output(int64_t n, int64_t k, int64_t s, int64_t p, int64_t d, bool ceil_mode) {
    const __int128 numerator = static_cast<__int128>(n) + (2 * static_cast<__int128>(p)) -
                               (static_cast<__int128>(d) * (k - 1)) - 1 + (ceil_mode ? s - 1 : 0);
    return numerator >= 0;
}

PoolMode parse_mode(const std::string& mode) {
    if (mode == "max") {
        return PoolMode::MAX;
    }
    if (mode == "avg") {
        return PoolMode::AVG;
    }
    if (mode == "adaptive_avg") {
        return PoolMode::ADAPTIVE_AVG;
    }
    if (mode == "adaptive_max") {
        return PoolMode::ADAPTIVE_MAX;
    }
    value_error(
        fmt::format("aten_pool: mode must be one of ('max', 'avg', 'adaptive_avg', 'adaptive_max'), got '{}'", mode));
}

// Python canonical_geometry: fills the geometry fields of attrs, or raises ValueError.
void resolve_geometry(
    AtenPoolParams& attrs,
    const std::string& mode,
    const std::vector<int64_t>& x_shape,
    const std::optional<std::vector<int64_t>>& kernel_size,
    const std::optional<std::vector<int64_t>>& stride,
    const std::optional<std::vector<int64_t>>& padding,
    const std::optional<std::vector<int64_t>>& dilation,
    bool ceil_mode,
    const std::optional<int64_t>& divisor_override,
    const std::optional<std::vector<int64_t>>& output_size) {
    size_t nd = 0;
    std::vector<int64_t> kernel, stride_t, padding_t, dilation_t, out;
    const bool windowed = attrs.mode == PoolMode::MAX || attrs.mode == PoolMode::AVG;
    if (windowed) {
        if (!kernel_size.has_value()) {
            value_error(fmt::format("aten_pool: mode '{}' needs kernel_size", mode));
        }
        if (output_size.has_value()) {
            value_error(fmt::format("aten_pool: mode '{}' takes no output_size", mode));
        }
        kernel = *kernel_size;
        nd = kernel.size();
        if (nd != 2 && nd != 3) {
            value_error(fmt::format("aten_pool: kernel_size must have 2 or 3 ints (nd = 2 or 3), got {}", seq(kernel)));
        }
        auto per_dim = [&](const std::optional<std::vector<int64_t>>& v, const char* name, int64_t fill) {
            if (!v.has_value()) {
                return std::vector<int64_t>(nd, fill);
            }
            if (v->size() != nd) {
                value_error(
                    fmt::format("aten_pool: {} must have {} ints (one per pooled dim), got {}", name, nd, seq(*v)));
            }
            return *v;
        };
        stride_t = (!stride.has_value() || stride->empty()) ? kernel : per_dim(stride, "stride", 0);
        padding_t = per_dim(padding, "padding", 0);
        dilation_t = per_dim(dilation, "dilation", 1);
        for (int64_t k : kernel) {
            if (k < 1) {
                value_error(fmt::format("aten_pool: kernel_size must be >= 1, got {}", seq(kernel)));
            }
        }
        for (int64_t s : stride_t) {
            if (s < 1) {
                value_error(fmt::format("aten_pool: stride must be >= 1, got {}", seq(stride_t)));
            }
        }
        for (size_t i = 0; i < nd; ++i) {
            if (padding_t[i] < 0 || padding_t[i] > kernel[i] / 2) {  // kernel_size >= 1: Python's //
                value_error(fmt::format("aten_pool: padding must be in [0, kernel_size // 2], got {}", seq(padding_t)));
            }
        }
        for (int64_t d : dilation_t) {
            if (d < 1) {
                value_error(fmt::format("aten_pool: dilation must be >= 1, got {}", seq(dilation_t)));
            }
        }
        if (attrs.mode == PoolMode::AVG) {
            for (int64_t d : dilation_t) {
                if (d != 1) {
                    value_error("aten_pool: avg has no dilation");
                }
            }
            if (divisor_override.has_value() && *divisor_override == 0) {
                value_error(
                    fmt::format("aten_pool: divisor_override must be a non-zero int, got {}", *divisor_override));
            }
        } else if (divisor_override.has_value()) {
            value_error("aten_pool: divisor_override is for mode 'avg' only");
        }
    } else {
        if (!output_size.has_value()) {
            value_error(fmt::format("aten_pool: mode '{}' needs output_size", mode));
        }
        std::vector<std::string_view> given;
        if (kernel_size.has_value()) {
            given.emplace_back("kernel_size");
        }
        if (stride.has_value()) {
            given.emplace_back("stride");
        }
        if (padding.has_value()) {
            given.emplace_back("padding");
        }
        if (dilation.has_value()) {
            given.emplace_back("dilation");
        }
        if (divisor_override.has_value()) {
            given.emplace_back("divisor_override");
        }
        if (!given.empty()) {
            value_error(fmt::format("aten_pool: mode '{}' takes no {}", mode, join_values(given)));
        }
        out = *output_size;
        nd = out.size();
        if (nd != 2 && nd != 3) {
            value_error(fmt::format("aten_pool: output_size must have 2 or 3 ints, got {}", seq(out)));
        }
        for (int64_t o : out) {
            if (o < 1) {
                value_error(fmt::format("aten_pool: output_size must be >= 1, got {}", seq(out)));
            }
        }
    }

    const size_t rank = x_shape.size();
    if (rank != nd + 1 && rank != nd + 2) {
        value_error(
            fmt::format("aten_pool: x of rank {} for a {}-D pool (needs rank {} or {})", rank, nd, nd + 1, nd + 2));
    }
    for (int64_t v : x_shape) {
        if (v == 0) {
            value_error(fmt::format("aten_pool: x has a dim of size 0: {}", seq(x_shape)));
        }
    }
    if (windowed) {
        for (size_t i = 0; i < nd; ++i) {
            const int64_t n = x_shape[rank - nd + i];
            if (!has_output(n, kernel[i], stride_t[i], padding_t[i], dilation_t[i], ceil_mode)) {
                value_error(fmt::format(
                    "aten_pool: output size is too small for x {} and geometry ({}, {}, {}, {}, {})",
                    seq(x_shape),
                    seq(kernel),
                    seq(stride_t),
                    seq(padding_t),
                    seq(dilation_t),
                    ceil_mode ? "True" : "False"));
            }
        }
        attrs.kernel = to_u32(kernel);
        attrs.stride = to_u32(stride_t);
        attrs.padding = to_u32(padding_t);
        attrs.dilation = to_u32(dilation_t);
        attrs.ceil_mode = ceil_mode;
        if (attrs.mode == PoolMode::AVG) {
            attrs.divisor_override = divisor_override;
        }
    } else {
        attrs.output_size = to_u32(out);
    }
}

bool is_sharded_config(const MemoryConfig& mc) { return mc.memory_layout() != TensorMemoryLayout::INTERLEAVED; }

}  // namespace

AtenPoolResult aten_pool(
    const Tensor& x,
    const std::string& mode,
    const std::optional<std::vector<int64_t>>& kernel_size,
    const std::optional<std::vector<int64_t>>& stride,
    const std::optional<std::vector<int64_t>>& padding,
    const std::optional<std::vector<int64_t>>& dilation,
    bool ceil_mode,
    bool count_include_pad,
    const std::optional<int64_t>& divisor_override,
    const std::optional<std::vector<int64_t>>& output_size,
    bool return_indices,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    // Python validate(), in its order.
    AtenPoolParams attrs;
    attrs.mode = parse_mode(mode);
    const DataType dtype = x.dtype();
    if (dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32 && dtype != DataType::INT32) {
        value_error(fmt::format("aten_pool: x must be held in bfloat16, float32 or int32, got {}", dtype));
    }
    if (return_indices && (attrs.mode == PoolMode::AVG || attrs.mode == PoolMode::ADAPTIVE_AVG)) {
        value_error(fmt::format("aten_pool: mode '{}' has no indices", mode));
    }
    if (dtype == DataType::INT32 && attrs.mode != PoolMode::MAX) {
        value_error(
            fmt::format("aten_pool: mode '{}' takes float x only (torch refuses integer {} pools)", mode, mode));
    }
    if (x.is_sharded()) {
        value_error("aten_pool: x must be interleaved (DRAM or L1), not sharded");
    }
    if (memory_config.has_value() && is_sharded_config(*memory_config)) {
        value_error("aten_pool: memory_config must be interleaved, not sharded");
    }
    const auto& logical = x.logical_shape();
    const std::vector<int64_t> x_shape(logical.cbegin(), logical.cend());
    resolve_geometry(
        attrs, mode, x_shape, kernel_size, stride, padding, dilation, ceil_mode, divisor_override, output_size);
    operations::aten_pool::check_support(x);

    // Only avg's divisor reads count_include_pad (CT arg 57 is 0 in every other mode, as in the Python), so the
    // other modes key the default: calls that build one program share one cache entry, as the generic route's did.
    attrs.count_include_pad = attrs.mode == PoolMode::AVG ? count_include_pad : true;
    attrs.return_indices = return_indices;
    attrs.output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG;

    std::optional<Tensor> output = output_tensor;
    std::optional<Tensor> output_indices;
    if (output_tensors.has_value()) {
        TT_FATAL(!output_tensor.has_value(), "aten_pool: give output_tensor or output_tensors, not both");
        const size_t expected = return_indices ? 2 : 1;
        TT_FATAL(
            output_tensors->size() <= expected,
            "aten_pool: output_tensor list has {} entries; the call returns {}",
            output_tensors->size(),
            expected);
        if (!output_tensors->empty()) {
            output = (*output_tensors)[0];
        }
        if (output_tensors->size() > 1) {
            output_indices = (*output_tensors)[1];
        }
    }

    std::vector<Tensor> outputs = ttnn::prim::aten_pool(x, output, output_indices, attrs);
    if (!return_indices) {
        return std::move(outputs[0]);
    }
    return std::make_tuple(std::move(outputs[0]), std::move(outputs[1]));
}

}  // namespace ttnn
