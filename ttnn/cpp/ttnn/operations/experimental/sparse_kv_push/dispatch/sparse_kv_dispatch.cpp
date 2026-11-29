// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_kv_dispatch.hpp"

#include "device/sparse_kv_dispatch_device_operation.hpp"
#include "ttnn/operations/experimental/sparse_kv_push/common/sparse_kv_push_common.hpp"
#include "ttnn/operations/experimental/sparse_kv_push/dispatch/device/kernels/kvd_common.hpp"
#include <tt-metalium/utils/math.hpp>

namespace ttnn::operations::experimental::sparse_kv_push {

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
    const GlobalSemaphore& credit_semaphore,
    const GlobalSemaphore& inbox_semaphore,
    uint32_t num_links,
    uint32_t rows_per_packet,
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
    bool single_program) {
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
        credit_semaphore,
        inbox_semaphore,
        num_links,
        rows_per_packet,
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
        single_program);
}

bool is_sparse_kv_dispatch_supported(
    MeshDevice* mesh_device, uint32_t stripe_chunk, uint32_t max_rows, uint32_t num_links) {
    // placement reads every chip's cores: all local (no multi-host mesh; checked first, the grid queries below need a
    // local chip)
    const auto shape = mesh_device->shape();
    for (const auto& c : tt::tt_metal::distributed::MeshCoordinateRange(shape)) {
        if (!mesh_device->is_local(c)) {
            return false;
        }
    }
    const bool stripe = stripe_chunk > 0 && stripe_chunk % 32 == 0 && stripe_chunk <= ::sparse_push::kMaxStripeChunk &&
                        max_rows > 0 && max_rows % stripe_chunk == 0;
    // the routing check the op's validation makes: every chip sends on the fabric links it has, whether or not an
    // axis wraps, as long as they cover every route
    if (num_links < 1 || num_links > 2 || shape.mesh_size() > ::sparse_push::plan_table::kMaxDevices || !stripe ||
        !plan_fits(mesh_device, max_rows) || !fabric_routes(mesh_device, num_links).ok()) {
        return false;
    }
    if (shape.dims() != 2 || shape[0] < 2 || shape[1] < 2 || shape[0] > 8 || shape[1] > 8) {
        return false;
    }
    const uint32_t n = shape.mesh_size();
    if (max_rows % (n * stripe_chunk) != 0 || max_rows > kvd::kMaxRows) {
        return false;
    }
    // the kernels' class, worker and producer limits for the K the whole grid gets: the worst case (a smaller grid's K
    // fits too; a grid whose larger K would not fit is rejected, though the model's smaller grid might fit)
    const auto grid = mesh_device->compute_with_storage_grid_size();
    if (!kvd3_geometry_fits(kv_dispatch_mesh(mesh_device, num_links), num_links, grid.x * grid.y)) {
        return false;
    }
    // every chip's fabric directions reach distinct neighbours (the device op's check)
    for (const auto& c : tt::tt_metal::distributed::MeshCoordinateRange(shape)) {
        const auto dirs = fabric_directions(mesh_device, c, num_links);
        for (size_t i = 0; i < dirs.size(); ++i) {
            for (size_t j = i + 1; j < dirs.size(); ++j) {
                if (dirs[i].neighbor == dirs[j].neighbor) {
                    return false;
                }
            }
        }
    }
    return true;
}

tt::tt_metal::TensorSpec sparse_kv_dispatch_replay_spec(
    MeshDevice* mesh_device, uint32_t max_rows, uint32_t stripe_chunk) {
    validate_stripe_chunk(stripe_chunk, max_rows);
    const uint64_t entries =
        sparse_kv_dispatch_replay_entries(max_rows, stripe_chunk, mesh_device->shape().mesh_size());
    const uint32_t pages = static_cast<uint32_t>((entries * 16 + 4095) / 4096);
    const tt::tt_metal::TensorLayout layout(
        DataType::UINT32,
        tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
    return tt::tt_metal::TensorSpec(Shape({1, 1, pages, 1024}), layout);
}

tt::tt_metal::TensorSpec sparse_kv_dispatch_output_spec(
    uint32_t distinct_rows, uint32_t max_rows, uint32_t stripe_chunk, uint32_t row_width, DataType dtype) {
    validate_stripe_chunk(stripe_chunk, max_rows);
    const tt::tt_metal::TensorLayout layout(
        dtype,
        tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
    // The owners' runs back to back: every distinct row a chip needs, at most every row of the cache.
    return tt::tt_metal::TensorSpec(Shape({1, 1, std::min(distinct_rows, max_rows), row_width}), layout);
}

Tensor sparse_kv_dispatch_create_output_buffer(
    MeshDevice* mesh_device,
    uint32_t distinct_rows,
    uint32_t max_rows,
    uint32_t stripe_chunk,
    uint32_t row_width,
    DataType dtype) {
    auto buffer = create_device_tensor(
        sparse_kv_dispatch_output_spec(distinct_rows, max_rows, stripe_chunk, row_width, dtype), mesh_device);
    buffer.update_tensor_topology(rows_over_every_chip(mesh_device->shape()));
    return buffer;
}

uint32_t sparse_kv_dispatch_inbox_slot_bytes(uint32_t max_rows, uint32_t stripe_chunk, uint32_t num_devices) {
    return inbox_slot_bytes(max_rows, stripe_chunk, num_devices);
}

}  // namespace ttnn::operations::experimental::sparse_kv_push
