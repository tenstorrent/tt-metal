// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::quasar {

// Quasar (Metal 2.0) softmax. Same contract as ttnn::softmax for the interleaved, non-sharded case over
// the last or second-to-last dimension: softmax(x) = exp(x - max(x)) / sum(exp(x - max(x))) along `dim`
// (numeric_stable=False skips the max subtraction). Without a compute_kernel_config the op resolves the config
// ttnn::softmax resolves for the same input; the output keeps the input's dtype and, without a memory_config,
// its memory config.
Tensor softmax(
    const Tensor& input_tensor,
    int dim = -1,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    bool numeric_stable = true,
    bool fast_and_approximate_mode = false);

}  // namespace ttnn::operations::experimental::quasar
