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
//   x              (N, C, H, W), TILE, DRAM interleaved, bfloat16 | float32
//   weight         the Conv2dWeight returned by aten_conv2d_prepare_weight
//   bias           [O] (TILE, DRAM interleaved, x's dtype) or none
//   stride / padding / dilation   an int or (h, w); padding symmetric per spatial dim
//   groups         must equal the weight's groups
//   memory_config  output placement (DRAM interleaved only; default DRAM interleaved)
//   output_tensor  preallocated output, of exactly the spec the op would allocate
//
// Returns (N, O, H_out, W_out), TILE, x's dtype. Malformed calls throw std::invalid_argument (ValueError); calls
// outside the support contract throw UnsupportedAxisValue / SupportRefusal.
Tensor aten_conv2d(
    const Tensor& x,
    const operations::aten_conv2d::Conv2dWeight& weight,
    const std::optional<Tensor>& bias = std::nullopt,
    const operations::aten_conv2d::IntOrPair& stride = operations::aten_conv2d::IntOrPair{int64_t{1}},
    const operations::aten_conv2d::IntOrPair& padding = operations::aten_conv2d::IntOrPair{int64_t{0}},
    const operations::aten_conv2d::IntOrPair& dilation = operations::aten_conv2d::IntOrPair{int64_t{1}},
    int64_t groups = 1,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

// torch's weight [O, I/G, kh, kw] (4-D) or its row-major storage [O, I/G*kh*kw] (2-D, with kernel_size) -> the
// prepared weight, written on the device by one program.
operations::aten_conv2d::Conv2dWeight aten_conv2d_prepare_weight(
    const Tensor& weight,
    int64_t groups = 1,
    const std::optional<operations::aten_conv2d::IntOrPair>& kernel_size = std::nullopt);

}  // namespace ttnn
