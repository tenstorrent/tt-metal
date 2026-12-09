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

#include <tt-metalium/base_types.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_conv2d {

// torch's int-or-pair argument (stride / padding / dilation / kernel_size): an int, or a sequence of one or two ints
// (one element expands, as ATen does). Anything else is a ValueError (std::invalid_argument).
using IntOrPair = std::variant<int64_t, std::vector<int64_t>>;

// The prepared weight (Python Conv2dWeight): opaque to callers, returned by ttnn.aten_conv2d_prepare_weight and passed
// back to ttnn.aten_conv2d. `tensor` is the op-owned device tensor in the core's prepared layout
// [1, 1, num_bands * K_band_tiles * 32, N_band_tiles * 32] (std::nullopt once deallocated). The binding exposes it as
// the Python class Conv2dWeight (shape, tensor, groups, dtype, deallocate(), the same __repr__).
struct Conv2dWeight {
    std::optional<Tensor> tensor;
    uint32_t out_channels = 0;
    uint32_t in_channels_per_group = 0;
    std::array<uint32_t, 2> kernel_size{};
    uint32_t groups = 1;
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;
};

// An (h, w) pair of an attribute. A plain aggregate (not std::array) so the op profiler's reflection can print it;
// indexed [0] = h, [1] = w like the std::array the planner reads.
struct HwPair {
    uint32_t h = 0;
    uint32_t w = 0;
    uint32_t operator[](size_t i) const { return i == 0 ? h : w; }
    HwPair& operator=(const std::array<uint32_t, 2>& a) {
        h = a[0];
        w = a[1];
        return *this;
    }
    // NOLINTNEXTLINE(google-explicit-constructor): the planner takes the pair as the std::array it always was
    operator std::array<uint32_t, 2>() const { return {h, w}; }
    static HwPair of(const std::array<uint32_t, 2>& a) { return HwPair{.h = a[0], .w = a[1]}; }
};

// aten_conv2d's attributes: what the caller chose, canonicalized by the entry (canonical_inputs), as scalars. The
// default program hash (every attribute + the tensor specs) is the key: everything here is structural. The plan is
// not an attribute: it is solved from these (planner.hpp solve_conv_plan, memoized) by the factory.
struct AtenConv2dParams {
    HwPair stride{1, 1};
    HwPair padding{0, 0};  // symmetric per spatial dim (top = bottom, left = right)
    HwPair dilation{1, 1};
    uint32_t groups = 1;
    uint32_t out_channels = 0;
    uint32_t in_channels_per_group = 0;
    HwPair kernel_size{1, 1};
    tt::tt_metal::MemoryConfig output_memory_config;  // DRAM interleaved (memory_config or the default)
    // compute_kernel_config(dtype): HiFi2 for bfloat16, HiFi4 for float32; fp32 DEST, exact math always.
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    // TT_CONV2D_FP32_SFPU == "1" (exact float32 on the SFPU), read by the entry per call.
    bool fp32_sfpu = false;
    // TT_CONV2D_NHWC_WIN_FALLBACK ("" unset, "sparse", "chunk", "chunk=N"), read by the entry per call.
    std::string win_fallback;
};

struct AtenConv2dInputs {
    const Tensor& x;                      // NCHW TILE, DRAM interleaved
    const Tensor& weight;                 // Conv2dWeight::tensor (the prepared layout)
    const std::optional<Tensor>& bias;    // [O] TILE, DRAM interleaved
    const Tensor& input_scratch;          // xs: NHWC TILE [N, H, W, C_in], DRAM, allocated by the entry per call
    const Tensor& output_scratch;         // ys: NHWC TILE [N, H_out, W_out, C_out], DRAM, allocated per call
    const std::optional<Tensor>& output;  // preallocated output (output_tensor)
};

// aten_conv2d_prepare_weight's attributes.
struct AtenConv2dPrepareWeightParams {
    uint32_t out_channels = 0;
    uint32_t in_channels_per_group = 0;
    HwPair kernel_size{1, 1};
    uint32_t groups = 1;
};

struct AtenConv2dPrepareWeightInputs {
    const Tensor& weight;  // torch's weight, 4-D [O, I/G, kh, kw] or 2-D [O, I/G*kh*kw], TILE, DRAM interleaved
};

// Refusals of the support contract, named after ttnn.operations._op_contract. The binding raises each as that Python
// type (UnsupportedAxisValue first: it derives from SupportRefusal there as here). SupportRefusal itself is what the
// plan solve raises when no window fits L1. EXCLUSIONS is empty: no ExcludedCell. ValueError cases throw
// std::invalid_argument.
struct SupportRefusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct UnsupportedAxisValue : SupportRefusal {
    using SupportRefusal::SupportRefusal;
};

}  // namespace ttnn::operations::aten_conv2d
