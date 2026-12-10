// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <tt_stl/fmt.hpp>  // the profiler formats the std::array attributes
#include <tt-metalium/base_types.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_conv2d {

// torch's int-or-pair argument (stride / padding / dilation / kernel_size): an int, or a sequence of one or two
// ints (one expands, as ATen does). Anything else is a ValueError (std::invalid_argument).
using IntOrPair = std::variant<int64_t, std::vector<int64_t>>;

// A weight prepared by aten_conv2d_prepare_weight (Python: Conv2dWeight, bound as a class). `tensor` is the op-owned
// prepared layout [1, 1, num_bands * K_band_tiles * 32, N_band_tiles * 32], nullopt once deallocated.
struct Conv2dWeight {
    std::optional<Tensor> tensor;
    uint32_t out_channels = 0;
    uint32_t in_channels_per_group = 0;
    std::array<uint32_t, 2> kernel_size{};
    uint32_t groups = 1;
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;
};

// Refinement 7 window fallback mode (TT_CONV2D_NHWC_WIN_FALLBACK, read by the entry per call): unset, "sparse",
// "chunk" (best chunk), "chunk=N".
enum class WinFallback : uint8_t { NONE, SPARSE, CHUNK };

// The convolution's attributes: the canonical call (canonical_inputs) and the resolved knobs, all structural: the
// default program hash covers them plus the tensor specs (x, prepared weight, bias, output, scratch).
struct AtenConv2dParams {
    uint32_t out_channels = 0;
    std::array<uint32_t, 2> kernel_size{};
    std::array<uint32_t, 2> stride{1, 1};
    std::array<uint32_t, 2> padding{0, 0};
    std::array<uint32_t, 2> dilation{1, 1};
    uint32_t groups = 1;
    tt::tt_metal::MemoryConfig output_memory_config;  // memory_config or DRAM interleaved
    bool fp32_sfpu = false;                           // TT_CONV2D_FP32_SFPU == "1" (float32 exact mode)
    WinFallback win_fallback = WinFallback::NONE;
    uint32_t win_fallback_chunk = 0;  // "chunk=N": N; else 0
    // the matmul's fidelity: the call's math_fidelity, none for the op's own (HiFi2 bfloat16, HiFi4 float32)
    std::optional<tt::tt_metal::MathFidelity> math_fidelity;
};

struct AtenConv2dInputs {
    const Tensor& x;                       // NCHW, TILE, DRAM interleaved
    const Tensor& weight;                  // the prepared weight tensor
    const std::optional<Tensor>& bias;     // [O], TILE, DRAM interleaved
    const std::optional<Tensor>& output;   // preallocated output (output_tensor)
    const std::optional<Tensor>& scratch;  // caller-held scratch (scratch_tensor): xs then ys
};

// aten_conv2d_nhwc's attributes (conv2d_nhwc.py's conv2d_nhwc, natively): the canonical geometry and the resolved
// knobs, all structural: the default program hash covers them plus the specs of the input, the prepared weight, the
// prepared bias and the output.
struct AtenConv2dNhwcParams {
    uint32_t out_channels = 0;
    std::array<uint32_t, 2> kernel_size{};
    std::array<uint32_t, 2> stride{1, 1};
    std::array<uint32_t, 4> padding{0, 0, 0, 0};  // top, bottom, left, right
    std::array<uint32_t, 2> dilation{1, 1};
    uint32_t groups = 1;
    bool fuse_relu = false;                           // activation="relu"
    tt::tt_metal::MemoryConfig output_memory_config;  // memory_config or DRAM interleaved
    // the matmul's fidelity: the call's math_fidelity, none for the op's own (HiFi2 bfloat16, HiFi4 float32, as
    // aten_conv2d's)
    std::optional<tt::tt_metal::MathFidelity> math_fidelity;
};

struct AtenConv2dNhwcInputs {
    const Tensor& input;                // (N, H, W, C_in), TILE, DRAM interleaved
    const Tensor& weight;               // the prepared weight tensor (aten_conv2d_prepare_weight's layout)
    const std::optional<Tensor>& bias;  // the prepared bias (conv2d_nhwc.prepare_conv2d_bias's layout)
};

// The weight preparation's attributes.
struct AtenConv2dPrepareWeightParams {
    uint32_t out_channels = 0;
    uint32_t in_channels_per_group = 0;
    std::array<uint32_t, 2> kernel_size{};
    uint32_t groups = 1;
};

struct AtenConv2dPrepareWeightInputs {
    const Tensor& weight;  // torch's weight, 4-D [O, I/G, kh, kw] or 2-D [O, I/G*kh*kw]
};

// Refusals, named after ttnn.operations._op_contract. SupportRefusal: the plan solve finds no window that fits L1
// (and the prepare plan's staging overflow is UnsupportedAxisValue, as the Python raises). EXCLUSIONS is empty, so
// there is no ExcludedCell.
struct SupportRefusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct UnsupportedAxisValue : SupportRefusal {
    using SupportRefusal::SupportRefusal;
};

}  // namespace ttnn::operations::aten_conv2d
