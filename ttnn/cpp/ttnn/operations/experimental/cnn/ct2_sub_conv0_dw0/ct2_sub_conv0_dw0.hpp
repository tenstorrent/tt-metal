// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental {

Tensor ct2_sub_conv0_dw0(
    const Tensor& input,
    const Tensor& lengths,
    const Tensor& w0_mat,
    const Tensor& w1_packed,
    const Tensor& e_sel,
    const Tensor& pw0_w,
    const Tensor& pw0_b,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width = 128,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt);

}  // namespace ttnn::experimental
