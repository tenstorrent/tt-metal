// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

enum class WindowTransfer : uint32_t { RESTORE, SAVE, SAVE_RESTORE };

Tensor window_history_transfer(
    const Tensor& workspace,
    const Tensor& history,
    const Tensor& slot,
    const Tensor& start,
    const Tensor& end,
    WindowTransfer mode,
    uint32_t layer,
    uint32_t layers,
    uint32_t slots,
    uint32_t sp_axis,
    const std::optional<GlobalSemaphore>& semaphore,
    bool local_history = false,
    const std::optional<CoreCoord>& local_core = std::nullopt);

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
