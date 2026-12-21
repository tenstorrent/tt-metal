// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// DeepSeek-V4.1-Flash fused KV compressor (one chip, prefill):
// p -> [pair pool, ratio 2] -> bf16 (RNE) -> RMSNorm -> bf16 latent (output 1) -> RoPE on the last 64 values
// -> rows >= valid zeroed -> 320-byte bfloat4_b row records (output 2).
//
// Refusals of the support contract throw UnsupportedAxisValue; other contract violations throw
// std::invalid_argument (ValueError in Python).
//
// output_tensors: optional preallocated (latent, records), each matching the spec the op would allocate.
std::tuple<Tensor, Tensor> ds41_kv_compressor(
    const Tensor& p,
    const Tensor& norm_weight,
    const Tensor& cos,
    const Tensor& sin,
    int64_t valid,
    double eps,
    const std::string& bf16_rounding = "rne",
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors = std::nullopt);

}  // namespace ttnn
