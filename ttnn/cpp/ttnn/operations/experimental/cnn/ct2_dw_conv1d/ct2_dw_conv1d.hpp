// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental {

Tensor ct2_dw_conv1d(
    const Tensor& input,
    const Tensor& weight_packed,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t kernel_size = 9,
    bool apply_silu = true,
    bool out_bfp8 = false,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt);

}  // namespace ttnn::experimental
