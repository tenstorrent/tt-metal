// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>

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

// aten_conv2d's NHWC core on NHWC tensors (ttnn.operations.aten_conv2d.conv2d_nhwc.conv2d_nhwc, natively): one device
// program, the core alone. torch-tt on ttnn runs its 1-D convolutions on it (H = 1, channels-last).
//
//   input_tensor    (N, H, W, C_in), TILE, DRAM interleaved, bfloat16 | float32
//   weight_tensor   the prepared weight (Conv2dWeight.tensor of aten_conv2d_prepare_weight), the input's dtype
//   kernel_size     int or (kh, kw)
//   out_channels    C_out
//   bias            the prepared bias (conv2d_nhwc.prepare_conv2d_bias), the weight's dtype, or none
//   stride / dilation   int or (h, w); padding int, (h, w) or (top, bottom, left, right)
//   padding_mode    "zeros" (reflect / replicate / circular: the Python op)
//   activation      none or "relu" (fused)
//   output_dtype / output_layout   the input's (the only values: other ones are the Python op's)
//   memory_config   output placement (DRAM interleaved only; default DRAM interleaved)
//   math_fidelity   the matmul's fidelity (default: HiFi2 bfloat16, HiFi4 float32, as aten_conv2d's)
// Returns (N, H_out, W_out, C_out), TILE, the input's dtype. Malformed calls throw std::invalid_argument (ValueError);
// calls outside the native contract (row-major or sharded tensors, block-float or mixed dtypes, the other padding
// modes: the Python op's paths) UnsupportedAxisValue, a plan that fits no L1 window SupportRefusal.
Tensor aten_conv2d_nhwc(
    const Tensor& input_tensor,
    const Tensor& weight_tensor,
    const operations::aten_conv2d::IntOrPair& kernel_size,
    int64_t out_channels,
    const std::optional<Tensor>& bias = std::nullopt,
    const operations::aten_conv2d::IntOrPair& stride = int64_t{1},
    const operations::aten_conv2d::IntOrPair& padding = int64_t{0},
    const operations::aten_conv2d::IntOrPair& dilation = int64_t{1},
    int64_t groups = 1,
    const std::string& padding_mode = "zeros",
    const std::optional<std::string>& activation = std::nullopt,
    const std::optional<DataType>& output_dtype = std::nullopt,
    const std::optional<Layout>& output_layout = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<tt::tt_metal::MathFidelity>& math_fidelity = std::nullopt);

}  // namespace ttnn
