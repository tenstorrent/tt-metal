// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include <optional>

namespace ttnn::experimental {

Tensor isunique(
    const Tensor& input,
    std::optional<int32_t> dim = std::nullopt,
    bool keepdim = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& out = std::nullopt);

}  // namespace ttnn::experimental
