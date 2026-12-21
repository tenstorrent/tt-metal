// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

enum class WindowTransfer : uint32_t {
    RESTORE,
    SAVE,
    SAVE_RESTORE,
    SAVE_DIRECT,
    SAVE_SHARDED,
    SAVE_REPLICA,
    RESTORE_REPLICA
};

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
    const GlobalSemaphore& semaphore);

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
