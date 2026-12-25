// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::transfer_sliding_window_kv_cache {

enum class WindowTransfer : uint32_t { RESTORE, SAVE, SAVE_RESTORE };

// Every device participates. The workspace holds two striped chunks. History entry
// (slot * layers + layer) lives on that index modulo the number of devices in SP-major order.
// Each entry is a ring of history_rows rows holding position p in row p % history_rows. RESTORE reads the
// 127 rows before start, SAVE writes the last history_rows rows of [start, end).
// The caller includes any per-slot padding in layers and serializes use of the semaphore.
Tensor transfer_sliding_window_kv_cache(
    const Tensor& workspace,
    const Tensor& history,
    const Tensor& slot,
    const Tensor& start,
    const Tensor& end,
    WindowTransfer mode,
    uint32_t layer,
    uint32_t layers,
    uint32_t slots,
    uint32_t history_rows,
    uint32_t sp_axis,
    const GlobalSemaphore& semaphore);

}  // namespace ttnn::operations::experimental::transfer_sliding_window_kv_cache

namespace ttnn::experimental {
using operations::experimental::transfer_sliding_window_kv_cache::transfer_sliding_window_kv_cache;
}  // namespace ttnn::experimental
