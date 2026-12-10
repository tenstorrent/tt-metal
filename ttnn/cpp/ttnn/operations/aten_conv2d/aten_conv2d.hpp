// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operations/aten_conv2d/device/aten_conv2d_device_operation_types.hpp"

namespace ttnn {

// torch.nn.functional.conv2d(x, w, bias, stride, padding, dilation, groups) on the device, NCHW in and out.
//
//   x               (N, C, H, W), TILE, DRAM interleaved, bfloat16 | float32
//   weight          a Conv2dWeight from aten_conv2d_prepare_weight (x's dtype, the call's groups)
//   bias            [O], TILE, DRAM interleaved, x's dtype, or none
//   stride / padding / dilation   int or (h, w); padding symmetric per spatial dim
//   memory_config   output placement (DRAM interleaved only; default DRAM interleaved)
//   output_tensor   preallocated output of exactly the spec the op would allocate
//   scratch_tensor  the NHWC scratch of aten_conv2d_scratch_tensor (allocated per call when absent)
//   math_fidelity   the matmul's fidelity (default: HiFi2 bfloat16, HiFi4 float32); the plan does not depend on it,
//                   so one scratch_tensor serves every fidelity
//
// Malformed calls throw std::invalid_argument (ValueError); calls outside SUPPORTED throw UnsupportedAxisValue, a plan
// that fits no L1 window SupportRefusal (device/aten_conv2d_device_operation_types.hpp).
Tensor aten_conv2d(
    const Tensor& x,
    const operations::aten_conv2d::Conv2dWeight& weight,
    const std::optional<Tensor>& bias = std::nullopt,
    const operations::aten_conv2d::IntOrPair& stride = int64_t{1},
    const operations::aten_conv2d::IntOrPair& padding = int64_t{0},
    const operations::aten_conv2d::IntOrPair& dilation = int64_t{1},
    int64_t groups = 1,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<Tensor>& scratch_tensor = std::nullopt,
    const std::optional<tt::tt_metal::MathFidelity>& math_fidelity = std::nullopt);

// The scratch tensor aten_conv2d uses for these arguments (DRAM interleaved TILE, x's dtype); a caller that keeps it
// passes it as scratch_tensor and pays no allocation per call.
Tensor aten_conv2d_scratch_tensor(
    const Tensor& x,
    const operations::aten_conv2d::Conv2dWeight& weight,
    const std::optional<Tensor>& bias = std::nullopt,
    const operations::aten_conv2d::IntOrPair& stride = int64_t{1},
    const operations::aten_conv2d::IntOrPair& padding = int64_t{0},
    const operations::aten_conv2d::IntOrPair& dilation = int64_t{1},
    int64_t groups = 1,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

// torch's weight [O, I/G, kh, kw] (4-D) or its row-major storage [O, I/G*kh*kw] (2-D, with kernel_size) on the device
// -> the prepared Conv2dWeight, written by one device program.
operations::aten_conv2d::Conv2dWeight aten_conv2d_prepare_weight(
    const Tensor& weight,
    int64_t groups = 1,
    const std::optional<operations::aten_conv2d::IntOrPair>& kernel_size = std::nullopt);

}  // namespace ttnn
