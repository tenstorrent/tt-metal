// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill {

// Pack local BF16 history rows into a newly allocated row-major UINT8 tensor.
Tensor pack_flash_bfp4_rows(const Tensor& values);

// All buffers are caller-owned. Each operation consumes one validated device record
// [slot, start, end] on an 8x4 mesh and writes the indicated outputs in place.

// Restore rotated input groups and update history, local IDs, positions, prefix, compute record and expert span in
// place.
Tensor prepare_flash_input(
    const Tensor& groups,
    const Tensor& record,
    const Tensor& history,
    const Tensor& tokens,
    const Tensor& positions,
    const Tensor& preceding,
    const Tensor& compute_record,
    const Tensor& committed,
    const Tensor& expert_span);

// Update the selected 5248-row BF16 ring. Return local causal indices if supplied, otherwise the ring.
Tensor update_flash_window(
    const Tensor& record, const Tensor& values, const Tensor& ring, std::optional<Tensor> indices);

Tensor plan_flash_window(const Tensor& record, const Tensor& ids, const Tensor& slot);
Tensor stage_flash_window(const Tensor& record, const Tensor& values, const Tensor& shard);
Tensor land_flash_window(
    const Tensor& record,
    const Tensor& compact,
    const Tensor& offsets,
    const Tensor& shard,
    const Tensor& ring,
    std::optional<Tensor> indices);

// One row-major shard per chip. The slot owns a stripe of 32 pairs in each 1024-pair slab.
Tensor stage_flash_index_keys(
    const Tensor& record,
    const Tensor& values,
    const Tensor& scales,
    const Tensor& storage,
    const Tensor& shard,
    const Tensor& rank_length,
    uint32_t capacity);

Tensor stage_flash_history(
    const Tensor& record,
    const Tensor& values,
    const Tensor& storage,
    const Tensor& shard,
    const Tensor& prefix,
    uint32_t capacity,
    bool rank_bound = false);

// Write local attention indices in window order then pair-position order.
// For a 512-column unstriped output, write just the absolute pair IDs for sparse_kv_plan.
// Before dispatch or replay validate record against the allocated window slots
// (slot < slots) and score capacity. The kernel uses the slot directly as an offset.
Tensor compose_flash_indices(
    const Tensor& record,
    const Tensor& scores,
    const Tensor& ranked,
    const Tensor& indices,
    uint32_t slots,
    bool striped,
    bool native_ties);

// Join a sparse_kv_plan compact ID table to the independently stored local window.
Tensor attach_flash_window(const Tensor& record, const Tensor& compact, const Tensor& indices, uint32_t slots);

// Write decoder snapshots or striped KV and FP8 index records to caller-owned pages.
// Both KV and keys start at the current compute chunk.
Tensor publish_flash_cache(
    const Tensor& record,
    const Tensor& values,
    const Tensor& pages,
    uint32_t capacity,
    uint32_t layer,
    bool snapshot,
    std::optional<Tensor> scales);

}  // namespace ttnn::operations::experimental::deepseek_prefill
