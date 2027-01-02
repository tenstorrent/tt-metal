// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental {

std::vector<Tensor> residual_mix(
    const Tensor& streams,
    const std::array<float, 3>& coefficients,
    const std::optional<std::array<float, 3>>& second_coefficients = std::nullopt,
    const std::optional<Tensor>& update = std::nullopt,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<std::array<float, 3>>& read_coefficients = std::nullopt);

}  // namespace ttnn::experimental
