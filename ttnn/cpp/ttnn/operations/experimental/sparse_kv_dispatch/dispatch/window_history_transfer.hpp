// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/transformer/sdpa/sparse_sdpa.hpp"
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

// Compact attention reads a separate buffer while one disjoint worker updates local history in place.
Tensor sparse_sdpa_with_history(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& indices,
    uint32_t v_dim,
    ttnn::transformer::SparseKVFormat kv_format,
    float scale,
    uint32_t k_chunk_size,
    const MemoryConfig& memory_config,
    const CoreRangeSet& attention_grid,
    const CoreCoord& history_core,
    const Tensor& workspace,
    const Tensor& history,
    const Tensor& slot,
    const Tensor& start,
    const Tensor& end,
    uint32_t layer,
    uint32_t layers,
    uint32_t slots,
    uint32_t sp_axis);

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
