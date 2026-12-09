// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_conv2d.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "device/aten_conv2d_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn {

namespace {

using operations::aten_conv2d::AtenConv2dParams;
using operations::aten_conv2d::AtenConv2dPrepareWeightParams;
using operations::aten_conv2d::Conv2dWeight;
using operations::aten_conv2d::IntOrPair;
using operations::aten_conv2d::UnsupportedAxisValue;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;

constexpr std::string_view kOp = "aten_conv2d";

// torch's int-or-pair argument as (h, w) (a 1-element sequence expands, as ATen does).
std::array<int64_t, 2> conv_as_pair(const IntOrPair& v, std::string_view name) {
    if (const auto* i = std::get_if<int64_t>(&v)) {
        return {*i, *i};
    }
    const auto& seq = std::get<std::vector<int64_t>>(v);
    if (seq.size() == 1) {
        return {seq[0], seq[0]};
    }
    if (seq.size() != 2) {
        throw std::invalid_argument(
            fmt::format("{}: {} must be an int or a pair of ints, got [{}]", kOp, name, fmt::join(seq, ", ")));
    }
    return {seq[0], seq[1]};
}

// torch's output extent of one spatial dim (Python floor division).
int64_t conv_extent(int64_t size, int64_t k, int64_t s, int64_t p, int64_t d) {
    const int64_t num = size + (2 * p) - (d * (k - 1)) - 1;
    int64_t q = num / s;
    if ((num % s != 0) && (num < 0)) {
        --q;
    }
    return q + 1;
}

bool is_dram_interleaved(const MemoryConfig& mc) {
    return mc.memory_layout() == TensorMemoryLayout::INTERLEAVED && mc.buffer_type() == BufferType::DRAM;
}

bool is_float_dtype(DataType dtype) { return dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32; }

std::string read_env(const char* name) {
    const char* value = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
    return value != nullptr ? std::string(value) : std::string();
}

}  // namespace

Tensor aten_conv2d(
    const Tensor& x,
    const Conv2dWeight& weight,
    const std::optional<Tensor>& bias,
    const IntOrPair& stride,
    const IntOrPair& padding,
    const IntOrPair& dilation,
    int64_t groups,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    // validate(), in the Python's order: ValueError first, then the support contract.
    if (!is_device_tensor(x)) {
        throw std::invalid_argument(fmt::format("{}: x must be on the device", kOp));
    }
    if (groups != int64_t{weight.groups}) {
        throw std::invalid_argument(
            fmt::format("{}: groups={} but the weight was prepared for groups={}", kOp, groups, weight.groups));
    }
    // canonical_inputs
    const auto& xs = x.logical_shape();
    if (xs.rank() != 4) {
        throw std::invalid_argument(fmt::format("{}: x must be 4-D (N, C, H, W), got shape {}", kOp, xs));
    }
    const auto s = conv_as_pair(stride, "stride");
    const auto p = conv_as_pair(padding, "padding");
    const auto d = conv_as_pair(dilation, "dilation");
    if (std::min(s[0], s[1]) < 1) {
        throw std::invalid_argument(
            fmt::format("{}: non-positive stride is not supported (stride=({}, {}))", kOp, s[0], s[1]));
    }
    if (std::min(d[0], d[1]) < 1) {
        throw std::invalid_argument(fmt::format("{}: dilation must be positive (dilation=({}, {}))", kOp, d[0], d[1]));
    }
    if (std::min(p[0], p[1]) < 0) {
        throw std::invalid_argument(
            fmt::format("{}: negative padding is not supported (padding=({}, {}))", kOp, p[0], p[1]));
    }
    if (groups < 1) {
        throw std::invalid_argument(fmt::format("{}: non-positive groups is not supported (groups={})", kOp, groups));
    }
    const int64_t n = xs[0], c = xs[1], h = xs[2], w = xs[3];
    const int64_t o = weight.out_channels, ig = weight.in_channels_per_group;
    const int64_t kh = weight.kernel_size[0], kw = weight.kernel_size[1];
    if (std::min({n, c, h, w, o, ig, kh, kw}) < 1) {
        throw std::invalid_argument(fmt::format(
            "{}: zero-size tensors (x {}, weight ({}, {}, {}, {})) are the caller's: an empty result needs no program",
            kOp,
            xs,
            o,
            ig,
            kh,
            kw));
    }
    if (o % groups != 0) {
        throw std::invalid_argument(fmt::format(
            "{}: given groups={}, expected the weight to be divisible by {} at dimension 0 (weight ({}, {}, {}, {}))",
            kOp,
            groups,
            groups,
            o,
            ig,
            kh,
            kw));
    }
    if (ig * groups != c) {
        throw std::invalid_argument(fmt::format(
            "{}: given groups={}, weight of size [{}, {}, {}, {}], expected x {} to have {} channels, but got {} "
            "channels instead",
            kOp,
            groups,
            o,
            ig,
            kh,
            kw,
            xs,
            ig * groups,
            c));
    }
    const int64_t ho = conv_extent(h, kh, s[0], p[0], d[0]);
    const int64_t wo = conv_extent(w, kw, s[1], p[1], d[1]);
    if (ho < 1 || wo < 1) {
        throw std::invalid_argument(
            fmt::format("{}: calculated output size ({} x {}) is too small (x {})", kOp, ho, wo, xs));
    }
    if (weight.dtype != x.dtype()) {
        throw std::invalid_argument(
            fmt::format("{}: input type ({}) and weight type ({}) should be the same", kOp, x.dtype(), weight.dtype));
    }
    if (bias.has_value()) {
        if (!is_device_tensor(*bias)) {
            throw std::invalid_argument(fmt::format("{}: bias must be on the device", kOp));
        }
        const auto& bs = bias->logical_shape();
        if (bs.rank() != 1 || int64_t{bs[0]} != o) {
            throw std::invalid_argument(fmt::format(
                "{}: given weight of size [{}, {}, {}, {}], expected bias to be 1-dimensional with {} elements, but "
                "got bias of size {}",
                kOp,
                o,
                ig,
                kh,
                kw,
                o,
                bs));
        }
        if (bias->dtype() != x.dtype()) {
            throw std::invalid_argument(fmt::format(
                "{}: input type ({}) and bias type ({}) should be the same", kOp, x.dtype(), bias->dtype()));
        }
    }
    // SUPPORTED (io_format is always nchw; every tagger axis is fully supported).
    if (!is_float_dtype(x.dtype())) {
        throw UnsupportedAxisValue(fmt::format("{}: dtype={} not in SUPPORTED [BFLOAT16, FLOAT32]", kOp, x.dtype()));
    }
    if (x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("{}: layout={} not in SUPPORTED [TILE]", kOp, x.layout()));
    }
    if (!is_dram_interleaved(x.memory_config())) {
        throw UnsupportedAxisValue(fmt::format("{}: x must be DRAM interleaved (got {})", kOp, x.memory_config()));
    }
    if (bias.has_value() && (bias->layout() != Layout::TILE || !is_dram_interleaved(bias->memory_config()))) {
        throw UnsupportedAxisValue(fmt::format("{}: the bias must be TILE, DRAM interleaved", kOp));
    }
    if (memory_config.has_value() && !is_dram_interleaved(*memory_config)) {
        throw UnsupportedAxisValue(
            fmt::format("{}: output memory_config must be DRAM interleaved (got {})", kOp, *memory_config));
    }
    if (!weight.tensor.has_value()) {
        throw std::invalid_argument(fmt::format("{}: the prepared weight was deallocated", kOp));
    }

    const AtenConv2dParams params{
        .stride = {static_cast<uint32_t>(s[0]), static_cast<uint32_t>(s[1])},
        .padding = {static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1])},
        .dilation = {static_cast<uint32_t>(d[0]), static_cast<uint32_t>(d[1])},
        .groups = static_cast<uint32_t>(groups),
        .out_channels = weight.out_channels,
        .in_channels_per_group = weight.in_channels_per_group,
        .kernel_size = operations::aten_conv2d::HwPair::of(weight.kernel_size),
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
        .math_fidelity = x.dtype() == DataType::BFLOAT16 ? MathFidelity::HiFi2 : MathFidelity::HiFi4,
        .fp32_sfpu = read_env("TT_CONV2D_FP32_SFPU") == "1",
        .win_fallback = read_env("TT_CONV2D_NHWC_WIN_FALLBACK"),
    };

    // The core's NHWC TILE scratch (xs / ys), op-internal, DRAM, allocated per call as the Python did.
    auto* device = x.device();
    const auto scratch = [&](uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
        return create_device_tensor(
            TensorSpec(
                ttnn::Shape({d0, d1, d2, d3}),
                TensorLayout(x.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
            device);
    };
    const Tensor input_scratch = scratch(xs[0], xs[2], xs[3], xs[1]);
    const Tensor output_scratch =
        scratch(xs[0], static_cast<uint32_t>(ho), static_cast<uint32_t>(wo), weight.out_channels);
    return ttnn::prim::aten_conv2d(x, *weight.tensor, bias, input_scratch, output_scratch, output_tensor, params);
}

Conv2dWeight aten_conv2d_prepare_weight(
    const Tensor& weight, int64_t groups, const std::optional<IntOrPair>& kernel_size) {
    if (!is_device_tensor(weight)) {
        throw std::invalid_argument(fmt::format("{}: weight must be on the device", kOp));
    }
    if (groups < 1) {
        throw std::invalid_argument(fmt::format("{}: non-positive groups is not supported (groups={})", kOp, groups));
    }
    const auto& ws = weight.logical_shape();
    int64_t o = 0, ig = 0, kh = 0, kw = 0;
    if (ws.rank() == 4) {
        o = ws[0];
        ig = ws[1];
        kh = ws[2];
        kw = ws[3];
        if (kernel_size.has_value()) {
            const auto k = conv_as_pair(*kernel_size, "kernel_size");
            if (k[0] != kh || k[1] != kw) {
                throw std::invalid_argument(
                    fmt::format("{}: kernel_size=({}, {}) does not match the weight shape {}", kOp, k[0], k[1], ws));
            }
        }
    } else if (ws.rank() == 2) {
        if (!kernel_size.has_value()) {
            throw std::invalid_argument(
                fmt::format("{}: a 2-D weight [O, I/groups*kh*kw] needs kernel_size=(kh, kw)", kOp));
        }
        const auto k = conv_as_pair(*kernel_size, "kernel_size");
        kh = k[0];
        kw = k[1];
        if (std::min(kh, kw) < 1 || int64_t{ws[1]} % (kh * kw) != 0) {
            throw std::invalid_argument(
                fmt::format("{}: a 2-D weight of shape {} is not [O, I/groups*{}*{}]", kOp, ws, kh, kw));
        }
        o = ws[0];
        ig = int64_t{ws[1]} / (kh * kw);
    } else {
        throw std::invalid_argument(
            fmt::format("{}: the weight must be [O, I/groups, kh, kw] or [O, I/groups*kh*kw], got shape {}", kOp, ws));
    }
    if (std::min({o, ig, kh, kw}) < 1) {
        throw std::invalid_argument(fmt::format("{}: zero-size weight {}", kOp, ws));
    }
    if (o % groups != 0) {
        throw std::invalid_argument(fmt::format(
            "{}: given groups={}, expected the weight to be divisible by {} at dimension 0 (weight {})",
            kOp,
            groups,
            groups,
            ws));
    }
    if (!is_float_dtype(weight.dtype())) {
        throw UnsupportedAxisValue(fmt::format("{}: weight dtype {} (bfloat16 and float32 only)", kOp, weight.dtype()));
    }
    if (weight.layout() != Layout::TILE || !is_dram_interleaved(weight.memory_config())) {
        throw UnsupportedAxisValue(fmt::format("{}: the weight must be TILE, DRAM interleaved", kOp));
    }
    const AtenConv2dPrepareWeightParams params{
        .out_channels = static_cast<uint32_t>(o),
        .in_channels_per_group = static_cast<uint32_t>(ig),
        .kernel_size = {static_cast<uint32_t>(kh), static_cast<uint32_t>(kw)},
        .groups = static_cast<uint32_t>(groups),
    };
    Tensor prepared = ttnn::prim::aten_conv2d_prepare_weight(weight, params);
    return Conv2dWeight{
        .tensor = std::move(prepared),
        .out_channels = params.out_channels,
        .in_channels_per_group = params.in_channels_per_group,
        .kernel_size = std::array<uint32_t, 2>(params.kernel_size),
        .groups = params.groups,
        .dtype = weight.dtype(),
    };
}

}  // namespace ttnn
