// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include "ttnn/types.hpp"

namespace ttnn {

Tensor gather(
    const Tensor& input_tensor,
    int8_t dim,
    const Tensor& input_index_tensor,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    std::optional<Tensor> optional_output_tensor = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt);

// Deprecated: sparse_grad must be false. Kept so existing callers (e.g. tt-mlir) keep building;
// remove once they move to the overload above. See https://github.com/tenstorrent/tt-metal/issues/64304.
// Not marked [[deprecated]]: tt-mlir calls it and builds with -Werror, so the attribute would break its build.
Tensor gather(
    const Tensor& input_tensor,
    int8_t dim,
    const Tensor& input_index_tensor,
    bool sparse_grad,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    std::optional<Tensor> optional_output_tensor = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt);

}  // namespace ttnn
