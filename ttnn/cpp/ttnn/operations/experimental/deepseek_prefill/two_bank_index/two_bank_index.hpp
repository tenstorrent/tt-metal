// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <array>
#include <optional>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental {
std::array<Tensor, 3> prepare_two_bank_window(
    const Tensor& start,
    const Tensor& end,
    const Tensor& offsets,
    uint32_t rows,
    uint32_t chunk,
    uint32_t local,
    uint32_t base,
    const std::optional<std::array<Tensor, 3>>& output_tensors = std::nullopt);
Tensor build_two_bank_indices(
    const Tensor& window_rows, const Tensor& topk, const std::optional<Tensor>& output_tensor = std::nullopt);
}  // namespace ttnn::experimental
