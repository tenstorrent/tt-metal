// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_conv2d.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>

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
using operations::aten_conv2d::WinFallback;

using Pair = std::array<int64_t, 2>;

// "a, b, ..." of a sequence of integers (fmt/ranges.h would clash with tt_stl's container formatters).
template <typename Seq>
std::string join_ints(const Seq& values) {
    std::string out;
    for (const auto& v : values) {
        if (!out.empty()) {
            out += ", ";
        }
        out += std::to_string(v);
    }
    return out;
}

std::string pair_repr(const IntOrPair& v) {
    if (const auto* i = std::get_if<int64_t>(&v)) {
        return std::to_string(*i);
    }
    return fmt::format("[{}]", join_ints(std::get<std::vector<int64_t>>(v)));
}

// as_pair: an int, or a sequence of one (expanded) or two ints.
Pair as_pair(const IntOrPair& v, std::string_view name) {
    if (const auto* i = std::get_if<int64_t>(&v)) {
        return {*i, *i};
    }
    const auto& vec = std::get<std::vector<int64_t>>(v);
    if (vec.size() == 1) {
        return {vec[0], vec[0]};
    }
    if (vec.size() != 2) {
        throw std::invalid_argument(
            fmt::format("aten_conv2d: {} must be an int or a pair of ints, got {}", name, pair_repr(v)));
    }
    return {vec[0], vec[1]};
}

int64_t floor_div(int64_t a, int64_t b) {
    const int64_t q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

int64_t conv_output_size(int64_t size, int64_t k, int64_t s, int64_t p, int64_t d) {
    return floor_div(size + (2 * p) - (d * (k - 1)) - 1, s) + 1;
}

bool is_dram_interleaved(const MemoryConfig& mc) {
    return mc.memory_layout() == TensorMemoryLayout::INTERLEAVED && mc.buffer_type() == BufferType::DRAM;
}

void check_device_tensor(const Tensor& t, std::string_view what) {
    if (!is_device_tensor(t)) {
        throw std::invalid_argument(fmt::format("aten_conv2d: {} must be on the device", what));
    }
}

std::array<uint32_t, 2> to_u32(const Pair& p) { return {static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1])}; }

constexpr std::string_view kSpace = " \t\n\r\f\v";

// int(v.split("=", 1)[1]) of _win_fallback_forced(): surrounding whitespace, an optional sign and decimal digits with
// single underscores between them; anything else is a ValueError. A negative or past-uint32 chunk matches no tap
// split (the forced solve finds nothing and the normal plan runs, as in Python); 0 and -0 are the best chunk.
uint32_t parse_forced_chunk(std::string_view text, const std::string& mode) {
    const auto invalid = [&mode]() {
        return std::invalid_argument(
            fmt::format("TT_CONV2D_NHWC_WIN_FALLBACK='{}': expected sparse, chunk or chunk=N", mode));
    };
    const size_t first = text.find_first_not_of(kSpace);
    if (first == std::string_view::npos) {
        throw invalid();
    }
    text = text.substr(first, text.find_last_not_of(kSpace) - first + 1);
    const bool negative = text.front() == '-';
    if (negative || text.front() == '+') {
        text.remove_prefix(1);
    }
    constexpr uint64_t kNoChunk = std::numeric_limits<uint32_t>::max();
    constexpr uint64_t kDecimalBase = 10;
    uint64_t value = 0;
    bool after_digit = false;
    for (const char c : text) {
        if (c == '_' && after_digit) {
            after_digit = false;
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c)) == 0) {
            throw invalid();
        }
        value = std::min(value * kDecimalBase + static_cast<uint64_t>(c - '0'), kNoChunk);
        after_digit = true;
    }
    if (!after_digit) {  // no digits, or a trailing underscore
        throw invalid();
    }
    return static_cast<uint32_t>(negative && value != 0 ? kNoChunk : value);
}

// The plan's environment knobs, read per call (conv2d_nhwc_program_descriptor.plan_env): TT_CONV2D_FP32_SFPU and
// TT_CONV2D_NHWC_WIN_FALLBACK.
void read_plan_env(AtenConv2dParams& params) {
    const char* sfpu = std::getenv("TT_CONV2D_FP32_SFPU");
    params.fp32_sfpu = sfpu != nullptr && std::string_view(sfpu) == "1";
    const char* fallback = std::getenv("TT_CONV2D_NHWC_WIN_FALLBACK");
    if (fallback == nullptr) {
        return;
    }
    // _win_fallback_forced(): stripped and lower-cased; empty = unset; anything else but the three forms is an error.
    const std::string_view raw(fallback);
    const size_t first = raw.find_first_not_of(kSpace);
    if (first == std::string_view::npos) {
        return;
    }
    std::string mode(raw.substr(first, raw.find_last_not_of(kSpace) - first + 1));
    for (char& c : mode) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    constexpr std::string_view kChunkEq = "chunk=";
    if (mode == "sparse") {
        params.win_fallback = WinFallback::SPARSE;
    } else if (mode == "chunk") {
        params.win_fallback = WinFallback::CHUNK;
    } else if (mode.starts_with(kChunkEq)) {
        params.win_fallback = WinFallback::CHUNK;
        params.win_fallback_chunk = parse_forced_chunk(std::string_view(mode).substr(kChunkEq.size()), mode);
    } else {
        throw std::invalid_argument(
            fmt::format("TT_CONV2D_NHWC_WIN_FALLBACK='{}': expected sparse, chunk or chunk=N", mode));
    }
}

// validate() of aten_conv2d.py, in its order: ValueError (std::invalid_argument), then UnsupportedAxisValue. Returns
// the attributes the call resolves to.
AtenConv2dParams resolve_conv_call(
    const Tensor& x,
    const Conv2dWeight& weight,
    const std::optional<Tensor>& bias,
    const IntOrPair& stride,
    const IntOrPair& padding,
    const IntOrPair& dilation,
    int64_t groups,
    const std::optional<MemoryConfig>& memory_config) {
    check_device_tensor(x, "x");
    if (groups != static_cast<int64_t>(weight.groups)) {
        throw std::invalid_argument(
            fmt::format("aten_conv2d: groups={} but the weight was prepared for groups={}", groups, weight.groups));
    }
    // canonical_inputs
    const auto& xs = x.logical_shape();
    if (xs.rank() != 4) {
        throw std::invalid_argument(fmt::format("aten_conv2d: x must be 4-D (N, C, H, W), got shape {}", xs));
    }
    const Pair s = as_pair(stride, "stride");
    const Pair p = as_pair(padding, "padding");
    const Pair d = as_pair(dilation, "dilation");
    if (std::min(s[0], s[1]) < 1) {
        throw std::invalid_argument(
            fmt::format("aten_conv2d: non-positive stride is not supported (stride=({}, {}))", s[0], s[1]));
    }
    if (std::min(d[0], d[1]) < 1) {
        throw std::invalid_argument(
            fmt::format("aten_conv2d: dilation must be positive (dilation=({}, {}))", d[0], d[1]));
    }
    if (std::min(p[0], p[1]) < 0) {
        throw std::invalid_argument(
            fmt::format("aten_conv2d: negative padding is not supported (padding=({}, {}))", p[0], p[1]));
    }
    if (groups < 1) {
        throw std::invalid_argument(
            fmt::format("aten_conv2d: non-positive groups is not supported (groups={})", groups));
    }
    const int64_t n = xs[0], c = xs[1], h = xs[2], w = xs[3];
    const int64_t o = weight.out_channels, ig = weight.in_channels_per_group;
    const int64_t kh = weight.kernel_size[0], kw = weight.kernel_size[1];
    if (std::min({n, c, h, w, o, ig, kh, kw}) < 1) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d: zero-size tensors (x {}, weight ({}, {}, {}, {})) are the caller's: an empty result needs no "
            "program",
            xs,
            o,
            ig,
            kh,
            kw));
    }
    if (o % groups != 0) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d: given groups={}, expected the weight to be divisible by {} at dimension 0 (weight ({}, {}, "
            "{}, {}))",
            groups,
            groups,
            o,
            ig,
            kh,
            kw));
    }
    if (ig * groups != c) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d: given groups={}, weight of size [{}, {}, {}, {}], expected x {} to have {} channels, but got "
            "{} channels instead",
            groups,
            o,
            ig,
            kh,
            kw,
            xs,
            ig * groups,
            c));
    }
    const int64_t ho = conv_output_size(h, kh, s[0], p[0], d[0]);
    const int64_t wo = conv_output_size(w, kw, s[1], p[1], d[1]);
    if (ho < 1 || wo < 1) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d: calculated output size ({} x {}) is too small (x {}, kernel ({}, {}), stride ({}, {}), "
            "padding ({}, {}), dilation ({}, {}))",
            ho,
            wo,
            xs,
            kh,
            kw,
            s[0],
            s[1],
            p[0],
            p[1],
            d[0],
            d[1]));
    }
    if (weight.dtype != x.dtype()) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d: input type ({}) and weight type ({}) should be the same", x.dtype(), weight.dtype));
    }
    if (bias.has_value()) {
        check_device_tensor(*bias, "bias");
        const auto& bs = bias->logical_shape();
        if (bs.rank() != 1 || static_cast<int64_t>(bs[0]) != o) {
            throw std::invalid_argument(fmt::format(
                "aten_conv2d: given weight of size [{}, {}, {}, {}], expected bias to be 1-dimensional with {} "
                "elements, but got bias of size {}",
                o,
                ig,
                kh,
                kw,
                o,
                bs));
        }
        if (bias->dtype() != x.dtype()) {
            throw std::invalid_argument(fmt::format(
                "aten_conv2d: input type ({}) and bias type ({}) should be the same", x.dtype(), bias->dtype()));
        }
    }
    // SUPPORTED (io_format, bias_mode and every tagged axis admit every value a well-formed call has)
    if (x.dtype() != DataType::BFLOAT16 && x.dtype() != DataType::FLOAT32) {
        throw UnsupportedAxisValue(
            fmt::format("aten_conv2d: dtype={} not in SUPPORTED [BFLOAT16, FLOAT32]", x.dtype()));
    }
    if (x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_conv2d: layout={} not in SUPPORTED [TILE]", x.layout()));
    }
    if (!is_dram_interleaved(x.memory_config())) {
        throw UnsupportedAxisValue(fmt::format("aten_conv2d: x must be DRAM interleaved (got {})", x.memory_config()));
    }
    if (bias.has_value() && (bias->layout() != Layout::TILE || !is_dram_interleaved(bias->memory_config()))) {
        throw UnsupportedAxisValue("aten_conv2d: the bias must be TILE, DRAM interleaved");
    }
    if (memory_config.has_value() && !is_dram_interleaved(*memory_config)) {
        throw UnsupportedAxisValue(
            fmt::format("aten_conv2d: output memory_config must be DRAM interleaved (got {})", *memory_config));
    }
    AtenConv2dParams params{
        .out_channels = static_cast<uint32_t>(o),
        .kernel_size = weight.kernel_size,
        .stride = to_u32(s),
        .padding = to_u32(p),
        .dilation = to_u32(d),
        .groups = static_cast<uint32_t>(groups),
        .output_memory_config = memory_config.has_value()
                                    ? *memory_config
                                    : MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM},
    };
    read_plan_env(params);
    return params;
}

// The prepared tensor of a validated call (ValueError when deallocated or of another layout).
const Tensor& prepared_tensor(const Tensor& x, const Conv2dWeight& weight, const AtenConv2dParams& params) {
    if (!weight.tensor.has_value()) {
        throw std::invalid_argument("aten_conv2d: the prepared weight was deallocated");
    }
    const auto& xs = x.logical_shape();
    const auto g = operations::aten_conv2d::planner::conv_geometry(
        {xs[0], xs[2], xs[3], xs[1]},
        params.out_channels,
        params.kernel_size,
        params.stride,
        params.padding,
        params.dilation,
        params.groups,
        x.dtype(),
        static_cast<uint32_t>(tt::tt_metal::hal::get_l1_alignment()));
    const auto expected = operations::aten_conv2d::planner::prepared_weight_shape(g);
    const auto& ps = weight.tensor->padded_shape();
    if (ps.rank() != 4 || ps[0] != expected[0] || ps[1] != expected[1] || ps[2] != expected[2] ||
        ps[3] != expected[3]) {
        throw std::invalid_argument(
            fmt::format("aten_conv2d: prepared weight shape {} != [{}]", ps, join_ints(expected)));
    }
    return *weight.tensor;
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
    const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& scratch_tensor,
    const std::optional<tt::tt_metal::MathFidelity>& math_fidelity) {
    AtenConv2dParams params = resolve_conv_call(x, weight, bias, stride, padding, dilation, groups, memory_config);
    params.math_fidelity = math_fidelity;
    const Tensor& prepared = prepared_tensor(x, weight, params);
    if (scratch_tensor.has_value()) {
        return ttnn::prim::aten_conv2d(x, prepared, bias, output_tensor, scratch_tensor, params);
    }
    // No caller scratch: solve the plan (memoized; SupportRefusal when nothing fits L1) and allocate this call's.
    const auto& plan = operations::aten_conv2d::planner::solve_conv_plan(
        operations::aten_conv2d::conv_plan_inputs(params, x, bias.has_value()));
    const std::optional<Tensor> scratch =
        create_device_tensor(operations::aten_conv2d::conv_scratch_spec(plan, x.dtype()), x.device());
    return ttnn::prim::aten_conv2d(x, prepared, bias, output_tensor, scratch, params);
}

Tensor aten_conv2d_scratch_tensor(
    const Tensor& x,
    const Conv2dWeight& weight,
    const std::optional<Tensor>& bias,
    const IntOrPair& stride,
    const IntOrPair& padding,
    const IntOrPair& dilation,
    int64_t groups,
    const std::optional<MemoryConfig>& memory_config) {
    const AtenConv2dParams params =
        resolve_conv_call(x, weight, bias, stride, padding, dilation, groups, memory_config);
    const auto& plan = operations::aten_conv2d::planner::solve_conv_plan(
        operations::aten_conv2d::conv_plan_inputs(params, x, bias.has_value()));
    return create_device_tensor(operations::aten_conv2d::conv_scratch_spec(plan, x.dtype()), x.device());
}

Conv2dWeight aten_conv2d_prepare_weight(
    const Tensor& weight, int64_t groups, const std::optional<IntOrPair>& kernel_size) {
    check_device_tensor(weight, "weight");
    if (groups < 1) {
        throw std::invalid_argument(
            fmt::format("aten_conv2d: non-positive groups is not supported (groups={})", groups));
    }
    const auto& shape = weight.logical_shape();
    int64_t o = 0, ig = 0, kh = 0, kw = 0;
    if (shape.rank() == 4) {
        o = shape[0];
        ig = shape[1];
        kh = shape[2];
        kw = shape[3];
        if (kernel_size.has_value() && as_pair(*kernel_size, "kernel_size") != Pair{kh, kw}) {
            throw std::invalid_argument(fmt::format(
                "aten_conv2d: kernel_size={} does not match the weight shape {}", pair_repr(*kernel_size), shape));
        }
    } else if (shape.rank() == 2) {
        if (!kernel_size.has_value()) {
            throw std::invalid_argument("aten_conv2d: a 2-D weight [O, I/groups*kh*kw] needs kernel_size=(kh, kw)");
        }
        const Pair k = as_pair(*kernel_size, "kernel_size");
        kh = k[0];
        kw = k[1];
        if (std::min(kh, kw) < 1 || static_cast<int64_t>(shape[1]) % (kh * kw) != 0) {
            throw std::invalid_argument(
                fmt::format("aten_conv2d: a 2-D weight of shape {} is not [O, I/groups*{}*{}]", shape, kh, kw));
        }
        o = shape[0];
        ig = static_cast<int64_t>(shape[1]) / (kh * kw);
    } else {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d: the weight must be [O, I/groups, kh, kw] or [O, I/groups*kh*kw], got shape {}", shape));
    }
    if (std::min({o, ig, kh, kw}) < 1) {
        throw std::invalid_argument(fmt::format("aten_conv2d: zero-size weight {}", shape));
    }
    if (o % groups != 0) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d: given groups={}, expected the weight to be divisible by {} at dimension 0 (weight {})",
            groups,
            groups,
            shape));
    }
    if (weight.dtype() != DataType::BFLOAT16 && weight.dtype() != DataType::FLOAT32) {
        throw UnsupportedAxisValue(
            fmt::format("aten_conv2d: weight dtype {} (bfloat16 and float32 only)", weight.dtype()));
    }
    if (weight.layout() != Layout::TILE || !is_dram_interleaved(weight.memory_config())) {
        throw UnsupportedAxisValue("aten_conv2d: the weight must be TILE, DRAM interleaved");
    }
    const AtenConv2dPrepareWeightParams params{
        .out_channels = static_cast<uint32_t>(o),
        .in_channels_per_group = static_cast<uint32_t>(ig),
        .kernel_size = {static_cast<uint32_t>(kh), static_cast<uint32_t>(kw)},
        .groups = static_cast<uint32_t>(groups),
    };
    // The staging refusal (UnsupportedAxisValue) before anything is allocated.
    (void)operations::aten_conv2d::planner::solve_prepare_plan(
        params,
        shape.rank() == 2,
        weight.dtype(),
        tt::tt_metal::tile_size(weight.dtype()),
        static_cast<uint32_t>(tt::tt_metal::hal::get_l1_alignment()));
    Tensor prepared = ttnn::prim::aten_conv2d_prepare_weight(weight, params);
    return Conv2dWeight{
        .tensor = std::move(prepared),
        .out_channels = params.out_channels,
        .in_channels_per_group = params.in_channels_per_group,
        .kernel_size = params.kernel_size,
        .groups = params.groups,
        .dtype = weight.dtype(),
    };
}

namespace {

// conv2d_nhwc._as_pad4: an int (every side), (h, w) (top = bottom = h, left = right = w) or (top, bottom, left,
// right); a one-element sequence expands as an int.
std::array<int64_t, 4> as_pad4(const IntOrPair& v) {
    if (const auto* i = std::get_if<int64_t>(&v)) {
        return {*i, *i, *i, *i};
    }
    const auto& vec = std::get<std::vector<int64_t>>(v);
    if (vec.size() == 1) {
        return {vec[0], vec[0], vec[0], vec[0]};
    }
    if (vec.size() == 2) {
        return {vec[0], vec[0], vec[1], vec[1]};
    }
    if (vec.size() == 4) {
        return {vec[0], vec[1], vec[2], vec[3]};
    }
    throw std::invalid_argument(fmt::format(
        "aten_conv2d_nhwc: padding must be an int, (h, w) or (top, bottom, left, right), got {}", pair_repr(v)));
}

std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

}  // namespace

Tensor aten_conv2d_nhwc(
    const Tensor& input_tensor,
    const Tensor& weight_tensor,
    const IntOrPair& kernel_size,
    int64_t out_channels,
    const std::optional<Tensor>& bias,
    const IntOrPair& stride,
    const IntOrPair& padding,
    const IntOrPair& dilation,
    int64_t groups,
    const std::string& padding_mode,
    const std::optional<std::string>& activation,
    const std::optional<DataType>& output_dtype,
    const std::optional<Layout>& output_layout,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::MathFidelity>& math_fidelity) {
    using operations::aten_conv2d::AtenConv2dNhwcParams;
    // ValueError (std::invalid_argument): what conv2d_nhwc rejects as malformed (conv_geometry's checks).
    if (!is_device_tensor(input_tensor)) {
        throw std::invalid_argument("aten_conv2d_nhwc: input_tensor must be on the device");
    }
    if (!is_device_tensor(weight_tensor)) {
        throw std::invalid_argument("aten_conv2d_nhwc: weight_tensor must be on the device");
    }
    if (bias.has_value() && !is_device_tensor(*bias)) {
        throw std::invalid_argument("aten_conv2d_nhwc: bias must be on the device");
    }
    const auto& xs = input_tensor.logical_shape();
    if (xs.rank() != 4) {
        throw std::invalid_argument(
            fmt::format("aten_conv2d_nhwc: the input must be 4-D (N, H, W, C_in), got shape {}", xs));
    }
    const Pair k = as_pair(kernel_size, "kernel_size");
    const Pair s = as_pair(stride, "stride");
    const std::array<int64_t, 4> p = as_pad4(padding);
    const Pair d = as_pair(dilation, "dilation");
    if (std::min({k[0], k[1], s[0], s[1], d[0], d[1], groups}) < 1 || std::min({p[0], p[1], p[2], p[3]}) < 0) {
        throw std::invalid_argument("aten_conv2d_nhwc: kernel/stride/dilation/groups must be >= 1 and padding >= 0");
    }
    const int64_t n = xs[0], h = xs[1], w = xs[2], c = xs[3];
    if (std::min({n, h, w, c, out_channels}) < 1) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d_nhwc: zero-size input {} or out_channels {}: an empty result needs no program",
            xs,
            out_channels));
    }
    if (c % groups != 0 || out_channels % groups != 0) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d_nhwc: C_in={} and C_out={} must be divisible by groups={}", c, out_channels, groups));
    }
    const int64_t ho = floor_div(h + p[0] + p[1] - (d[0] * (k[0] - 1)) - 1, s[0]) + 1;
    const int64_t wo = floor_div(w + p[2] + p[3] - (d[1] * (k[1] - 1)) - 1, s[1]) + 1;
    if (ho < 1 || wo < 1) {
        throw std::invalid_argument(fmt::format("aten_conv2d_nhwc: empty output ({}x{})", ho, wo));
    }
    // UnsupportedAxisValue: a well-formed call outside the native contract. conv2d_nhwc.py (the Python op) also runs
    // row-major and sharded tensors, block-float and mixed dtypes and the reflect / replicate / circular padding modes.
    const DataType dtype = input_tensor.dtype();
    if (dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32) {
        throw UnsupportedAxisValue(
            fmt::format("aten_conv2d_nhwc: dtype={} not in the native SUPPORTED [BFLOAT16, FLOAT32]", dtype));
    }
    if (weight_tensor.dtype() != dtype) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_conv2d_nhwc: weight_dtype={} differs from the input's {} (mixed dtypes: the Python op)",
            weight_tensor.dtype(),
            dtype));
    }
    if (output_dtype.has_value() && *output_dtype != dtype) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_conv2d_nhwc: output_dtype={} differs from the input's {} (mixed dtypes: the Python op)",
            *output_dtype,
            dtype));
    }
    if (input_tensor.layout() != Layout::TILE || (output_layout.has_value() && *output_layout != Layout::TILE)) {
        throw UnsupportedAxisValue("aten_conv2d_nhwc: TILE input and output only (row-major: the Python op)");
    }
    if (!is_dram_interleaved(input_tensor.memory_config())) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_conv2d_nhwc: the input must be DRAM interleaved (got {}; shards: the Python op)",
            input_tensor.memory_config()));
    }
    if (padding_mode != "zeros") {
        throw UnsupportedAxisValue(fmt::format(
            "aten_conv2d_nhwc: padding_mode='{}' not in the native SUPPORTED ['zeros'] (the Python op has reflect, "
            "replicate and circular)",
            padding_mode));
    }
    const std::string act = activation.has_value() ? to_lower(*activation) : "none";
    if (act != "none" && act != "relu") {
        throw UnsupportedAxisValue(
            fmt::format("aten_conv2d_nhwc: activation='{}' not in SUPPORTED ['none', 'relu']", act));
    }
    if (memory_config.has_value() && !is_dram_interleaved(*memory_config)) {
        throw UnsupportedAxisValue(
            fmt::format("aten_conv2d_nhwc: output memory_config must be DRAM interleaved (got {})", *memory_config));
    }
    if (weight_tensor.layout() != Layout::TILE || !is_dram_interleaved(weight_tensor.memory_config())) {
        throw UnsupportedAxisValue("aten_conv2d_nhwc: the prepared weight must be TILE, DRAM interleaved");
    }
    if (bias.has_value() && (bias->layout() != Layout::TILE || !is_dram_interleaved(bias->memory_config()))) {
        throw UnsupportedAxisValue("aten_conv2d_nhwc: the prepared bias must be TILE, DRAM interleaved");
    }
    const AtenConv2dNhwcParams params{
        .out_channels = static_cast<uint32_t>(out_channels),
        .kernel_size = to_u32(k),
        .stride = to_u32(s),
        .padding =
            {static_cast<uint32_t>(p[0]),
             static_cast<uint32_t>(p[1]),
             static_cast<uint32_t>(p[2]),
             static_cast<uint32_t>(p[3])},
        .dilation = to_u32(d),
        .groups = static_cast<uint32_t>(groups),
        .fuse_relu = act == "relu",
        .output_memory_config = memory_config.has_value()
                                    ? *memory_config
                                    : MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM},
        .math_fidelity = math_fidelity,
    };
    // The prepared weight / bias against the call's layout (ValueError, as conv2d_nhwc: prepared for another site).
    const auto g = operations::aten_conv2d::conv_nhwc_geometry(params, input_tensor);
    const auto ws = operations::aten_conv2d::planner::prepared_weight_shape(g);
    const auto& wp = weight_tensor.padded_shape();
    if (wp.rank() != 4 || wp[0] != ws[0] || wp[1] != ws[1] || wp[2] != ws[2] || wp[3] != ws[3]) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d_nhwc: prepared weight shape {} != [{}]; it was prepared for a different conv site",
            wp,
            join_ints(ws)));
    }
    if (bias.has_value()) {
        const std::array<uint32_t, 4> bs{1, 1, 32, g.num_bands * g.N_band_tiles * 32};
        const auto& bp = bias->padded_shape();
        if (bp.rank() != 4 || bp[0] != bs[0] || bp[1] != bs[1] || bp[2] != bs[2] || bp[3] != bs[3] ||
            bias->dtype() != weight_tensor.dtype()) {
            throw std::invalid_argument(fmt::format(
                "aten_conv2d_nhwc: prepared bias shape {} != [{}] (or dtype differs from the weight)",
                bp,
                join_ints(bs)));
        }
    }
    // The solve (memoized on its inputs): SupportRefusal when no window fits L1, before anything is allocated.
    (void)operations::aten_conv2d::planner::solve_conv_plan(
        operations::aten_conv2d::conv_nhwc_plan_inputs(params, input_tensor, bias.has_value()));
    return ttnn::prim::aten_conv2d_nhwc(input_tensor, weight_tensor, bias, params);
}

}  // namespace ttnn
