// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <internal/service/service_core_manager.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <internal/mesh_device.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_spec.hpp"

// Helpers of the D2D stream service (d2d_stream_service.cpp), its only user,
// which reaches them qualified as stream_service_common::. The H2D and D2H
// socket services (ttnn/core/services/{h2d,d2h}_socket_service.cpp) use their
// own copy in ttnn/core/services/socket_service_common.hpp, so the two copies can
// differ, and do: this one carries FP8_E4M3 through a UINT8 placeholder
// (make_zero_host_tensor + with_placeholder_dtype), while
// socket_service_common.hpp's make_zero_host_tensor rejects FP8_E4M3.
namespace tt::tt_metal::stream_service_common {

// Build a single-shard host tensor with zero-initialised data of size `spec`.
// Used purely to feed the mapper at construction time so we can extract a
// TensorTopology + per-shard spec before any user data exists. The bytes are
// never read.
// TODO: replace with a direct "topology from MeshMapperConfig + global shape"
// helper once one exists upstream, so we can skip allocating `spec`-many bytes
// just to throw them away.
inline ttnn::Tensor make_zero_host_tensor(const tt::tt_metal::TensorSpec& spec) {
    const size_t bytes = spec.compute_packed_buffer_size_bytes();
    switch (spec.data_type()) {
        case DataType::BFLOAT16:
            return ttnn::Tensor::from_vector<bfloat16>(std::vector<bfloat16>(bytes / sizeof(bfloat16)), spec);
        case DataType::FLOAT32:
            return ttnn::Tensor::from_vector<float>(std::vector<float>(bytes / sizeof(float)), spec);
        case DataType::INT32:
            return ttnn::Tensor::from_vector<int32_t>(std::vector<int32_t>(bytes / sizeof(int32_t)), spec);
        case DataType::INT8:
            return ttnn::Tensor::from_vector<int8_t>(std::vector<int8_t>(bytes / sizeof(int8_t)), spec);
        case DataType::UINT8:
            return ttnn::Tensor::from_vector<uint8_t>(std::vector<uint8_t>(bytes / sizeof(uint8_t)), spec);
        case DataType::UINT16:
            return ttnn::Tensor::from_vector<uint16_t>(std::vector<uint16_t>(bytes / sizeof(uint16_t)), spec);
        case DataType::BFLOAT4_B:
        case DataType::BFLOAT8_B:
        case DataType::MXFP8_E4M3:
        case DataType::MXFP8_E5M2:
        case DataType::MXFP6_E2M3:
        case DataType::MXFP6_E3M2:
        case DataType::MXFP4:
        case DataType::MXINT8:
        case DataType::MXINT4:
        case DataType::MXINT2:
            // Block-float and MX formats pack a shared exponent per group of datums, so the
            // packed byte count is NOT element_count * sizeof. from_vector requires a
            // buffer of exactly logical-volume elements and (per its contract) `float`
            // for block formats; it tilizes + quantizes internally.
            return ttnn::Tensor::from_vector<float>(std::vector<float>(spec.logical_shape().volume()), spec);
        case DataType::UINT32:
            return ttnn::Tensor::from_vector<uint32_t>(std::vector<uint32_t>(bytes / sizeof(uint32_t)), spec);
        // The mesh mapper does not take FP8_E4M3 host tensors (the TensorToMesh / aggregate_tensor
        // restriction). The placeholder's bytes are never read: the mapper only needs its shape, layout
        // and memory config to derive the topology and per-shard shape. So build it as UINT8, which has
        // the same one-byte element and so the same pages; with_placeholder_dtype() puts FP8_E4M3 back
        // on the per-shard spec, so backings and wire stay FP8_E4M3.
        case DataType::FP8_E4M3: {
            const TensorSpec placeholder(
                spec.logical_shape(), TensorLayout(DataType::UINT8, spec.page_config(), spec.memory_config()));
            return ttnn::Tensor::from_vector<uint8_t>(
                std::vector<uint8_t>(placeholder.compute_packed_buffer_size_bytes()), placeholder);
        }
        case DataType::INVALID: TT_THROW("StreamService: invalid global_spec data type");
    }
    TT_THROW("Unreachable");
}

// The per-shard spec of a mapped make_zero_host_tensor(global_spec): the placeholder's, with global_spec's
// dtype where the placeholder stood in with another one (FP8_E4M3 as UINT8). The stand-in must give the
// same pages, so the restored spec is checked to have the placeholder's padded shape and byte size.
inline tt::tt_metal::TensorSpec with_placeholder_dtype(
    const tt::tt_metal::TensorSpec& per_shard, const tt::tt_metal::TensorSpec& global_spec) {
    if (per_shard.data_type() == global_spec.data_type()) {
        return per_shard;
    }
    TensorSpec restored(
        per_shard.logical_shape(),
        TensorLayout(global_spec.data_type(), per_shard.page_config(), per_shard.memory_config()));
    TT_FATAL(
        restored.padded_shape() == per_shard.padded_shape() &&
            restored.compute_packed_buffer_size_bytes() == per_shard.compute_packed_buffer_size_bytes(),
        "StreamService: a {} per-shard spec (padded {}, {} B) differs in pages from its {} placeholder's (padded {}, "
        "{} B)",
        global_spec.data_type(),
        restored.padded_shape(),
        restored.compute_packed_buffer_size_bytes(),
        per_shard.data_type(),
        per_shard.padded_shape(),
        per_shard.compute_packed_buffer_size_bytes());
    return restored;
}

// Picks the largest `pages_per_chunk` (and therefore largest `socket_page_size`)
// that fits in `scratch_cb_size_bytes` and divides `tensor_num_pages` evenly
// (no ragged last chunk), falling back to 1 in the worst case (e.g. a prime
// page count). The result is a socket wire-format contract: sender and receiver
// MUST derive the same plan or the fabric transfer desyncs.
struct ChunkPlan {
    uint32_t socket_page_size;  // bytes per socket page (== pages_per_chunk * tensor_page_size)
    uint32_t num_socket_pages;  // socket pages per full transfer (== tensor_num_pages / pages_per_chunk)
    uint32_t pages_per_chunk;   // tensor pages drained per socket page
};

inline ChunkPlan derive_chunk_plan(
    uint32_t tensor_page_size, uint32_t tensor_num_pages, uint32_t scratch_cb_size_bytes) {
    TT_FATAL(tensor_page_size > 0, "StreamService: tensor page size must be > 0");
    TT_FATAL(tensor_num_pages > 0, "StreamService: backing tensor must have at least one page");
    TT_FATAL(
        scratch_cb_size_bytes >= tensor_page_size,
        "StreamService: scratch_cb_size_bytes ({} B) must be >= tensor page size ({} B)",
        scratch_cb_size_bytes,
        tensor_page_size);

    const uint32_t max_pages_per_chunk_by_cb = scratch_cb_size_bytes / tensor_page_size;
    uint32_t pages_per_chunk = std::min(tensor_num_pages, max_pages_per_chunk_by_cb);
    while (pages_per_chunk > 1 && (tensor_num_pages % pages_per_chunk) != 0) {
        --pages_per_chunk;
    }
    TT_FATAL(
        pages_per_chunk > 0,
        "StreamService: derived pages_per_chunk == 0 (tensor_page_size={}, tensor_num_pages={}, "
        "scratch_cb_size_bytes={}); the socket FIFO must hold at least one tensor page",
        tensor_page_size,
        tensor_num_pages,
        scratch_cb_size_bytes);
    return ChunkPlan{
        .socket_page_size = pages_per_chunk * tensor_page_size,
        .num_socket_pages = tensor_num_pages / pages_per_chunk,
        .pages_per_chunk = pages_per_chunk,
    };
}

// Number of cores in an inclusive CoreRange (worker-grid mcast destination count
// + sync-arithmetic target).
inline uint32_t core_range_size(const CoreRange& range) {
    return (range.end_coord.x - range.start_coord.x + 1) * (range.end_coord.y - range.start_coord.y + 1);
}

// Per-coord worker-sync CT-arg block. `data_ready_sem_addr` is the mesh-wide worker-grid
// GlobalSemaphore; `counter_addr` is the per-coord service-core L1 word.
// All zero when disabled.
struct WorkerSyncArgs {
    bool enabled = false;
    uint32_t data_ready_sem_addr = 0;
    uint32_t counter_addr = 0;
    uint32_t mcast_noc_x_start = 0;
    uint32_t mcast_noc_y_start = 0;
    uint32_t mcast_noc_x_end = 0;
    uint32_t mcast_noc_y_end = 0;
    uint32_t num_workers = 0;
};

inline WorkerSyncArgs make_worker_sync_args(
    IDevice* device,
    const CoreRange& worker_cores,
    uint32_t num_workers,
    uint32_t data_ready_sem_addr,
    uint32_t counter_addr,
    bool enabled) {
    WorkerSyncArgs ws;
    const auto start_phys = device->worker_core_from_logical_core(worker_cores.start_coord);
    const auto end_phys = device->worker_core_from_logical_core(worker_cores.end_coord);
    ws.enabled = enabled;
    ws.data_ready_sem_addr = data_ready_sem_addr;
    ws.counter_addr = counter_addr;
    ws.mcast_noc_x_start = static_cast<uint32_t>(start_phys.x);
    ws.mcast_noc_y_start = static_cast<uint32_t>(start_phys.y);
    ws.mcast_noc_x_end = static_cast<uint32_t>(end_phys.x);
    ws.mcast_noc_y_end = static_cast<uint32_t>(end_phys.y);
    ws.num_workers = num_workers;
    return ws;
}

// Claim one service core per participating coord on `mesh`, skipping any cores
// already claimed via ServiceCoreManager. This lets multiple services (e.g. an
// H2D + a D2D sender, or inbound + outbound D2D) share a device without
// re-picking an already-taken core and TT_FATALing in claim(). `side` is a
// human-readable label used in the error message only.
inline std::map<distributed::MeshCoordinate, CoreCoord> claim_service_cores(
    const std::shared_ptr<distributed::MeshDevice>& mesh,
    const std::vector<distributed::MeshCoordinate>& coords,
    const char* side) {
    auto& svc = internal::service_core_manager(*mesh);
    std::map<distributed::MeshCoordinate, CoreCoord> service_cores;
    for (const auto& coord : coords) {
        auto* d = tt::tt_metal::internal::get_device(*mesh, coord);
        const auto claimable = svc.get_claimable_cores(d);
        const auto already_claimed = svc.claimed_cores(d->id());
        std::optional<CoreCoord> chosen;
        for (const auto& c : claimable) {
            if (!already_claimed.contains(c)) {
                chosen = c;
                break;
            }
        }
        TT_FATAL(
            chosen.has_value(),
            "StreamService: no unclaimed {} service core on device at coord {} ({} claimable, {} already claimed)",
            side,
            coord,
            claimable.size(),
            already_claimed.size());
        svc.claim(d, {*chosen});
        service_cores.emplace(coord, *chosen);
    }
    return service_cores;
}

}  // namespace tt::tt_metal::stream_service_common
