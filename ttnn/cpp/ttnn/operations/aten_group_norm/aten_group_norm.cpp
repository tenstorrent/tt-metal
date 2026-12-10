// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_group_norm.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "device/aten_group_norm_device_operation.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn {

namespace {

using operations::aten_group_norm::AtenGroupNormInputs;
using operations::aten_group_norm::AtenGroupNormParams;
using operations::aten_group_norm::MemoryFormat;
using operations::aten_group_norm::UnsupportedAxisValue;

bool allocated_on_device(const Tensor& t) { return is_device_tensor(t) && t.is_allocated(); }

std::vector<int64_t> dims_of(const Tensor& t) {
    const auto& shape = t.logical_shape();
    std::vector<int64_t> dims;
    dims.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        dims.push_back(static_cast<int64_t>(shape[static_cast<int32_t>(i)]));
    }
    return dims;
}

// Python's tuple text: (a, b) and (a,).
std::string tuple_text(const std::vector<int64_t>& dims) {
    if (dims.size() == 1) {
        return fmt::format("({},)", dims[0]);
    }
    return fmt::format("({})", fmt::join(dims, ", "));
}

std::string list_text(const std::vector<int64_t>& dims) { return fmt::format("[{}]", fmt::join(dims, ", ")); }

// _check_contract of aten_group_norm.py, in its order: ValueError (std::invalid_argument), and the weight / bias
// dtype that differs from x's (UnsupportedAxisValue). The type checks of its scalars are the binding's
// (aten_group_norm_nanobind.cpp): a C++ caller passes typed values.
MemoryFormat check_contract(
    const Tensor& x,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    int64_t num_samples,
    int64_t channels,
    int64_t hxw,
    int64_t group,
    const std::string& memory_format,
    const std::optional<MemoryConfig>& memory_config) {
    MemoryFormat format = MemoryFormat::CONTIGUOUS;
    if (memory_format == "channels_last") {
        format = MemoryFormat::CHANNELS_LAST;
    } else if (memory_format != "contiguous") {
        throw std::invalid_argument(fmt::format(
            "aten_group_norm: memory_format must be one of ('contiguous', 'channels_last'), got '{}'", memory_format));
    }
    if (group <= 0) {
        throw std::invalid_argument(
            fmt::format("aten_group_norm: Expected number of groups to be greater than 0, got {}", group));
    }
    if (num_samples <= 0 || channels <= 0 || hxw <= 0) {
        throw std::invalid_argument(fmt::format(
            "aten_group_norm: an empty input (N={}, C={}, HxW={}) is the caller's (no program)",
            num_samples,
            channels,
            hxw));
    }
    if (channels % group != 0) {
        throw std::invalid_argument(fmt::format(
            "aten_group_norm: Expected number of channels in input to be divisible by num_groups, but got C={} and "
            "num_groups={}",
            channels,
            group));
    }
    if (!allocated_on_device(x)) {
        throw std::invalid_argument("aten_group_norm: x must be an allocated tensor on a device");
    }
    const std::vector<int64_t> shape = dims_of(x);
    if (format == MemoryFormat::CHANNELS_LAST) {
        const std::vector<int64_t> want{num_samples, 1, hxw, channels};
        if (shape != want) {
            throw std::invalid_argument(fmt::format(
                "aten_group_norm: a channels_last x must be (N, 1, HxW, C) = {}, got {}",
                tuple_text(want),
                tuple_text(shape)));
        }
    } else {
        int64_t spatial = 1;
        for (size_t i = 2; i < shape.size(); ++i) {
            spatial *= shape[i];
        }
        if (shape.size() < 2 || shape[0] != num_samples || shape[1] != channels || spatial != hxw) {
            throw std::invalid_argument(fmt::format(
                "aten_group_norm: Expected x of shape (N, C, *) = ({}, {}, *) with prod(*) = HxW = {}, got {}",
                num_samples,
                channels,
                hxw,
                list_text(shape)));
        }
    }
    if (x.memory_config().is_sharded()) {
        throw std::invalid_argument("aten_group_norm: a sharded x is not valid (interleaved DRAM or L1 only)");
    }
    if (memory_config.has_value() && memory_config->is_sharded()) {
        throw std::invalid_argument(
            "aten_group_norm: a sharded output memory_config is not valid (interleaved DRAM or L1 only)");
    }
    for (const auto& [name, t] :
         {std::pair<const char*, const std::optional<Tensor>&>{"weight", weight},
          std::pair<const char*, const std::optional<Tensor>&>{"bias", bias}}) {
        if (!t.has_value()) {
            continue;
        }
        if (!allocated_on_device(*t)) {
            throw std::invalid_argument(
                fmt::format("aten_group_norm: {} must be None or an allocated tensor on x's device", name));
        }
        if (t->device() != x.device()) {
            throw std::invalid_argument(fmt::format("aten_group_norm: {} is on another device than x", name));
        }
        if (dims_of(*t) != std::vector<int64_t>{channels}) {
            throw std::invalid_argument(fmt::format(
                "aten_group_norm: Expected {} to be a vector of size equal to the number of channels in input, but "
                "got {} of shape {} and input of shape {}",
                name,
                name,
                list_text(dims_of(*t)),
                list_text(shape)));
        }
        if (t->layout() != Layout::TILE) {
            throw std::invalid_argument(
                fmt::format("aten_group_norm: {} must be a TILE tensor, got {}", name, t->layout()));
        }
        if (t->memory_config().is_sharded()) {
            throw std::invalid_argument(
                fmt::format("aten_group_norm: a sharded {} is not valid (interleaved DRAM or L1 only)", name));
        }
        if (t->dtype() != x.dtype()) {
            throw UnsupportedAxisValue(fmt::format(
                "aten_group_norm: {} dtype {} differs from x's {} (mixed precision is not supported)",
                name,
                t->dtype(),
                x.dtype()));
        }
    }
    return format;
}

}  // namespace

std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>> aten_group_norm(
    const Tensor& x,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    int64_t num_samples,
    int64_t channels,
    int64_t hxw,
    int64_t group,
    double eps,
    bool return_stats,
    const std::string& memory_format,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    namespace op = operations::aten_group_norm;
    const MemoryFormat format =
        check_contract(x, weight, bias, num_samples, channels, hxw, group, memory_format, memory_config);
    const std::vector<std::optional<Tensor>> no_outputs;
    const std::vector<std::optional<Tensor>>& given = output_tensors.has_value() ? *output_tensors : no_outputs;
    const AtenGroupNormParams params{
        .num_samples = static_cast<uint32_t>(num_samples),
        .channels = static_cast<uint32_t>(channels),
        .hxw = static_cast<uint32_t>(hxw),
        .num_groups = static_cast<uint32_t>(group),
        .eps = eps,
        .return_stats = return_stats,
        .memory_format = format,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    // The framework allocates the outputs before it validates: a refused call is refused here, allocating nothing.
    op::check_support(params, AtenGroupNormInputs{.input = x, .weight = weight, .bias = bias, .output_tensors = given});
    // The programs take eps as fp32 bits; the Python packed it with struct.pack("<f"), which refuses a finite eps that
    // rounds beyond the float32 range.
    TT_FATAL(
        !std::isfinite(eps) || std::isfinite(static_cast<float>(eps)),
        "aten_group_norm: eps={} is out of the float32 range",
        eps);
    std::vector<std::optional<Tensor>> outputs = ttnn::prim::aten_group_norm(x, weight, bias, given, params);
    return {
        *outputs[op::output_index::OUT],
        std::move(outputs[op::output_index::MEAN]),
        std::move(outputs[op::output_index::RSTD])};
}

}  // namespace ttnn
