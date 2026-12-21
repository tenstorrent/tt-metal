// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_kv_dispatch.hpp"

#include "device/sparse_kv_dispatch_device_operation.hpp"
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/sparse_kv_dispatch_common.hpp"
#include "ttnn/operations/experimental/sparse_kv_dispatch/dispatch/device/kernels/dispatch_common.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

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
    uint32_t num_links,
    uint32_t batch_index,
    const std::optional<Tensor>& batch_index_tensor,
    uint32_t batch_slot_num_layers,
    uint32_t batch_slot_layer_idx,
    const std::optional<CoreRangeSet>& core_grid,
    uint32_t part,
    bool skip_exchange,
    uint32_t sp_axis,
    uint32_t replay,
    const std::optional<Tensor>& replay_buffer,
    uint32_t replay_generation,
    bool single_program,
    const std::optional<Tensor>& workspace,
    const std::optional<Tensor>& history,
    const std::optional<Tensor>& window_start,
    uint32_t history_layers,
    uint32_t history_layer,
    bool tp_sharded_queries,
    bool sharded_history) {
    return ttnn::prim::sparse_kv_dispatch(
        input_tensor,
        output_tensor,
        table,
        rank_table,
        inbox,
        stripe_chunk,
        max_rows,
        fence_semaphore,
        arrived_semaphore,
        barrier_semaphore,
        inbox_semaphore,
        num_links,
        batch_index,
        batch_index_tensor,
        batch_slot_num_layers,
        batch_slot_layer_idx,
        core_grid,
        part,
        skip_exchange,
        sp_axis,
        replay,
        replay_buffer,
        replay_generation,
        single_program,
        workspace,
        history,
        window_start,
        history_layers,
        history_layer,
        tp_sharded_queries,
        sharded_history);
}

bool is_sparse_kv_dispatch_supported(
    MeshDevice* mesh_device, uint32_t stripe_chunk, uint32_t max_rows, uint32_t num_links) {
    // A mesh shared by several hosts is supported: each host reads its own chips' cores for the placement, and the
    // ranks exchange them (build_placement). The checks below use the mesh's grid and the fabric's routes only.
    if (mesh_device->get_devices().empty()) {  // (a rank that drives no chip of the mesh launches nothing)
        return false;
    }
    const auto shape = mesh_device->shape();
    if (num_links < 1 || num_links > 2 || shape.mesh_size() > kPlanTableMaxDevices ||
        !stripe_chunk_ok(stripe_chunk, max_rows) || !plan_word_ranks_fit(shape.mesh_size(), stripe_chunk, max_rows) ||
        !plan_fits(mesh_device, max_rows)) {
        return false;
    }
    if (shape.dims() != 2 || shape[0] < 2 || shape[1] < 2 || shape[0] > 8 || shape[1] > 8) {
        return false;
    }
    const uint32_t n = shape.mesh_size();
    if (max_rows % (uint64_t{n} * stripe_chunk) != 0 || max_rows > kMaxRows) {
        return false;
    }
    // the kernels' class, worker and producer limits for the K the whole grid gets: the worst case (a smaller grid's K
    // fits too; a grid whose larger K would not fit is rejected, though the model's smaller grid might fit)
    const auto grid = mesh_device->compute_with_storage_grid_size();
    // the routing check the op's validation makes: every chip sends on the fabric links it has, whether or not an
    // axis wraps, as long as they cover every route
    const auto& routes = fabric_routes(mesh_device, num_links);
    return routes.ok() && dispatch_geometry_fits(routes.mesh, num_links, grid.x * grid.y);
}

tt::tt_metal::TensorSpec sparse_kv_dispatch_replay_spec(
    MeshDevice* mesh_device, uint32_t max_rows, uint32_t stripe_chunk) {
    validate_stripe_chunk(stripe_chunk, max_rows);
    const uint64_t entries =
        sparse_kv_dispatch_replay_entries(max_rows, stripe_chunk, mesh_device->shape().mesh_size());
    const uint32_t pages = static_cast<uint32_t>((entries + kReplayEntriesPerPage - 1) / kReplayEntriesPerPage);
    const tt::tt_metal::TensorLayout layout(
        DataType::UINT32,
        tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
    return tt::tt_metal::TensorSpec(Shape({1, 1, pages, kReplayPageBytes / sizeof(uint32_t)}), layout);
}

Tensor sparse_kv_dispatch_create_output_buffer(
    MeshDevice* mesh_device,
    uint32_t distinct_rows,
    uint32_t max_rows,
    uint32_t stripe_chunk,
    uint32_t row_width,
    DataType dtype) {
    validate_stripe_chunk(stripe_chunk, max_rows);
    const tt::tt_metal::TensorLayout layout(
        dtype,
        tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
    // The owners' runs back to back: every distinct row a chip needs, at most every row of the cache.
    auto buffer = create_device_tensor(
        tt::tt_metal::TensorSpec(Shape({1, 1, std::min(distinct_rows, max_rows), row_width}), layout), mesh_device);
    buffer.update_tensor_topology(rows_over_every_chip(mesh_device->shape()));
    return buffer;
}

uint32_t sparse_kv_dispatch_inbox_slot_bytes(uint32_t max_rows, uint32_t stripe_chunk, uint32_t num_devices) {
    validate_stripe_chunk(stripe_chunk, max_rows);
    TT_FATAL(
        num_devices >= 1 && num_devices <= kPlanTableMaxDevices,
        "sparse_kv_dispatch_inbox_slot_bytes: 1 to {} chips, got {}",
        kPlanTableMaxDevices,
        num_devices);
    return inbox_slot_bytes(max_rows, stripe_chunk, num_devices);
}

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
