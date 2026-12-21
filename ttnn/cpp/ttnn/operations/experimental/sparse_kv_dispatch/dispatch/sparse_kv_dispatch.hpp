// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

// Which of a requester's needed rows a dispatch sends (its `part`).
enum class SparseKvDispatchPart : uint32_t {
    kAll,     // every needed row
    kPrefix,  // the rows of the blocks before the one holding the plan's chunk start (rows earlier chunks wrote)
    kRest,    // every needed row after the prefix
};

// The KV rows every chip's top-k needs, sent over sparse_dispatch_2d-style trees into `output_tensor`, the compact
// buffer (sparse_kv_dispatch_create_output_buffer), at the pages sparse_kv_plan's compact indices address. `table`
// and `rank_table` are this chip's sparse_kv_plan outputs; `inbox` holds one slot per chip. The four semaphores are
// persistent words on the core grid, zero between calls.
Tensor sparse_kv_dispatch(
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    const Tensor& table,
    const Tensor& rank_table,
    const Tensor& inbox,
    uint32_t stripe_chunk,
    uint32_t max_rows,
    const GlobalSemaphore& fence_semaphore,
    const GlobalSemaphore& arrived_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    const GlobalSemaphore& inbox_semaphore,
    uint32_t num_links = 2,
    uint32_t batch_index = 0,
    const std::optional<Tensor>& batch_index_tensor = std::nullopt,
    uint32_t batch_slot_num_layers = 1,
    uint32_t batch_slot_layer_idx = 0,
    const std::optional<CoreRangeSet>& core_grid = std::nullopt,
    uint32_t part = 0,
    bool skip_exchange = false,
    uint32_t sp_axis = 0,
    uint32_t replay = 0,
    const std::optional<Tensor>& replay_buffer = std::nullopt,
    uint32_t replay_generation = 0,
    bool single_program = false,
    const std::optional<Tensor>& workspace = std::nullopt,
    const std::optional<Tensor>& history = std::nullopt,
    const std::optional<Tensor>& window_start = std::nullopt,
    uint32_t history_layers = 0,
    uint32_t history_layer = 0,
    bool tp_sharded_queries = false,
    bool sharded_history = false);

// Whether sparse_kv_dispatch (and the plan it reads) can serve a cache of `max_rows` rows in blocks of `stripe_chunk`
// rows on `mesh_device` with `num_links` links: a 2D fabric (FABRIC_2D or a torus on either or both axes) on a local 2D
// mesh of 2 to 8 chips an axis that every chip can route on with `num_links` links, every chip reaching distinct
// neighbours, a cache geometry the plan fits, and `max_rows` a whole number of slabs.
bool is_sparse_kv_dispatch_supported(
    MeshDevice* mesh_device, uint32_t stripe_chunk, uint32_t max_rows, uint32_t num_links = 2);

// Allocates the compact buffer the dispatch lands rows in for up to `distinct_rows` needed rows a chip, for a cache
// of `max_rows` rows in blocks of `stripe_chunk` with rows of `row_width` `dtype` elements: [1, 1, rows, row_width]
// ROW_MAJOR interleaved DRAM, labelled sharded over its rows across every chip (each chip's rows differ).
Tensor sparse_kv_dispatch_create_output_buffer(
    MeshDevice* mesh_device,
    uint32_t distinct_rows,
    uint32_t max_rows,
    uint32_t stripe_chunk,
    uint32_t row_width,
    DataType dtype);

// Bytes of one chip's slot in the dispatch's inbox (the plan table's header and that owner's block bitmaps).
uint32_t sparse_kv_dispatch_inbox_slot_bytes(uint32_t max_rows, uint32_t stripe_chunk, uint32_t num_devices);

// The routing record sparse_kv_dispatch's replay needs: [1, 1, pages, 1024] UINT32 (4 KB pages), interleaved DRAM,
// per chip, one per plan build that replays.
tt::tt_metal::TensorSpec sparse_kv_dispatch_replay_spec(
    MeshDevice* mesh_device, uint32_t max_rows, uint32_t stripe_chunk);

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch

namespace ttnn::experimental {
using operations::experimental::sparse_kv_dispatch::is_sparse_kv_dispatch_supported;
using operations::experimental::sparse_kv_dispatch::sparse_kv_dispatch;
using operations::experimental::sparse_kv_dispatch::sparse_kv_dispatch_create_output_buffer;
using operations::experimental::sparse_kv_dispatch::sparse_kv_dispatch_inbox_slot_bytes;
using operations::experimental::sparse_kv_dispatch::sparse_kv_dispatch_replay_spec;
}  // namespace ttnn::experimental
