// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::kda {

std::vector<Tensor> load_state(
    const Tensor& recurrent,
    const Tensor& convolution,
    uint32_t layer,
    uint32_t num_layers,
    uint32_t chunk_size,
    uint32_t slot = 0,
    uint32_t start = 0,
    uint32_t end = 0,
    const std::optional<Tensor>& metadata = std::nullopt,
    uint32_t updates_per_token = 1,
    const std::vector<uint32_t>& history_page_order = {});

std::vector<Tensor> store_state(
    const Tensor& recurrent,
    const Tensor& convolution,
    const Tensor& carry,
    const Tensor& taps,
    uint32_t layer,
    uint32_t num_layers,
    uint32_t slot = 0,
    const std::optional<Tensor>& metadata = std::nullopt,
    const std::vector<uint32_t>& history_page_order = {});

}  // namespace ttnn::experimental::kda
