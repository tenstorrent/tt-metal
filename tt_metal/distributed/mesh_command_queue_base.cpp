// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/fmt.hpp>
#include "mesh_command_queue_base.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/utils/program_cache.hpp>
#include <api/tt-metalium/experimental/pinned_memory.hpp>
#include <api/tt-metalium/experimental/shard_data_transfer.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tt-logger/tt-logger.hpp>
#include <utility>

#include "tt-metalium/memory/buffer/buffer.hpp"
#include "tt-metalium/vocabulary/mesh_coord.hpp"
#include "tt_metal/distributed/mesh_workload_utils.hpp"
#include "tt_metal/impl/buffers/dispatch.hpp"
#include "tt_metal/impl/program/dispatch.hpp"
#include "tt_metal/impl/trace/dispatch.hpp"
#include "tt_metal/impl/tensor/pinned_upload.hpp"
#include "tt_metal/impl/threading/thread_pool.hpp"
#include <tt-metalium/observability/capture_hooks.hpp>
#include "tt_cluster.hpp"
#include "dispatch/dispatch_settings.hpp"
#include "dispatch/host_cq.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/distributed/mesh_event_impl.hpp"

namespace tt::tt_metal::distributed {

namespace {

// The smallest range holding every shard's device.
std::optional<MeshCoordinateRange> shard_device_range(const std::vector<ShardDataTransfer>& shard_data_transfers) {
    if (shard_data_transfers.empty()) {
        return std::nullopt;
    }
    MeshCoordinate start = shard_data_transfers.front().shard_coord();
    MeshCoordinate end = start;
    for (const auto& shard_data_transfer : shard_data_transfers) {
        const MeshCoordinate coord = shard_data_transfer.shard_coord();
        for (int32_t dim = 0; dim < static_cast<int32_t>(coord.dims()); ++dim) {
            start[dim] = std::min(start[dim], coord[dim]);
            end[dim] = std::max(end[dim], coord[dim]);
        }
    }
    return MeshCoordinateRange(start, end);
}

// On a mesh that spans hosts, active hosts coordinate completed-workload reclamation every K uncached dispatches via
// a fixed-size per-sub-device watermark all_reduce(MIN). 64 amortizes the cross-host collective to <2% of uncached
// dispatches while bounding peak retained factory allocations (GlobalSemaphores, buffers, op-owned L1 tensors) to
// ~64 workloads between reclamation passes. This is a polling cadence, not a hard retention cap: genuinely running
// workloads are never freed early and non-blocking dispatches never wait on the device.
//
// Precondition: active ranks must invoke uncached dispatches, hold_until_complete(), and release_completed_workloads()
// collectively in lockstep (required by the MultiHostMeshRuntime.md 51-55) so
// uncached_dispatches_since_reclaim_ and held_seq_ remain aligned across hosts. held_seq_ is intentionally monotonic
// and must not be reset in take_held_workloads_nolock() or release_held_workloads_nolock():
// compute_local_watermarks_nolock() relies on monotonicity while api_mutex_ is unlocked across all_reduce so newly
// pushed workloads cannot be detached early.
constexpr std::uint64_t k_cross_host_reclaim_interval = 64;

// Derived from k_cross_host_reclaim_interval: warn when at least one full cross-host reclaim interval's worth of
// uncached workloads remains held after a reclamation pass, indicating sustained non-completion (e.g. a gated or
// long-running workload) rather than normal in-flight buffering. Doubles while pressure persists to rate-limit logs,
// and resets once the held count drops below this threshold.
constexpr std::size_t k_held_workload_warning_threshold = k_cross_host_reclaim_interval;

}  // namespace

ReleasedWorkloads::ReleasedWorkloads() = default;
ReleasedWorkloads::~ReleasedWorkloads() = default;
ReleasedWorkloads::ReleasedWorkloads(ReleasedWorkloads&&) noexcept = default;
ReleasedWorkloads& ReleasedWorkloads::operator=(ReleasedWorkloads&&) noexcept = default;
bool ReleasedWorkloads::empty() const noexcept { return owners_.empty(); }
void ReleasedWorkloads::clear() noexcept { owners_.clear(); }

struct MeshCommandQueueBase::HeldWorkload {
    std::uint64_t seq = 0;
    SubDeviceId sub_device_id;
    // A host-notify event on sub_device_id, recorded right before this queue enqueued its next InFlight (FD) or SD
    // workload on that sub-device.
    std::optional<MeshEvent> completion;
    program_cache::detail::CachedProgramFactory owner;
};

MeshCommandQueueBase::MeshCommandQueueBase(
    MeshDevice* mesh_device,
    uint32_t id,
    std::shared_ptr<ThreadPool> dispatch_thread_pool,
    std::function<std::lock_guard<std::mutex>()> lock_api_function) :
    MeshCommandQueue(mesh_device, id),
    dispatch_thread_pool_(std::move(dispatch_thread_pool)),
    lock_api_function_(std::move(lock_api_function)),
    host_transfer_stats_(&mesh_device->impl().metal_context().host_transfer_stats()) {}

MeshCommandQueueBase::~MeshCommandQueueBase() = default;

MeshCommandQueueBase::ScopedTransferStats::ScopedTransferStats(
    MeshCommandQueueBase& cq,
    HostTransferCategory category,
    std::optional<MeshCoordinateRange> device_range,
    ttsl::Span<const SubDeviceId> sub_device_ids,
    uint64_t bytes) :
    category_(
        category == HostTransferCategory::BufferWriteFastDispatch && ScopedProgramBinaryUpload::active()
            ? HostTransferCategory::ProgramBinariesFastDispatch
            : category),
    device_range_(std::move(device_range)),
    sub_device_ids_(sub_device_ids),
    bytes_(bytes) {
    if (!cq.host_transfer_stats_->enabled()) {
        return;
    }
    cq_ = &cq;
    cq_->transfer_bytes_.store(0, std::memory_order_relaxed);
    cq_->begin_transfer_stats(category_, device_range_, sub_device_ids_);
}

MeshCommandQueueBase::ScopedTransferStats::~ScopedTransferStats() {
    try {
        close();
    } catch (const std::exception& e) {
        log_warning(tt::LogMetal, "Failed to record a host transfer for TT_METAL_HOST_TRANSFER_STATS: {}", e.what());
    }
}

void MeshCommandQueueBase::ScopedTransferStats::close() {
    if (cq_ == nullptr) {
        return;
    }
    auto* cq = std::exchange(cq_, nullptr);
    cq->end_transfer_stats(
        category_, bytes_ + cq->transfer_bytes_.exchange(0, std::memory_order_relaxed), device_range_, sub_device_ids_);
}

uint64_t MeshCommandQueueBase::host_bytes_written(
    Buffer& shard_view, uint64_t region_size, const tt::tt_metal::CoreRangeSet* logical_core_filter) {
    if (logical_core_filter == nullptr) {
        return region_size;
    }
    // Filtered writes are sharded only; an interleaved one writes nothing or fails.
    if (!is_sharded(shard_view.buffer_layout())) {
        return 0;
    }
    const auto& mapping = *shard_view.get_buffer_page_mapping();
    uint64_t pages = 0;
    for (uint32_t core_id = 0; core_id < mapping.all_cores.size(); ++core_id) {
        if (!logical_core_filter->contains(mapping.all_cores[core_id])) {
            continue;
        }
        for (const auto& core_mapping : mapping.core_page_mappings[core_id]) {
            for (const auto& host_range : core_mapping.host_ranges) {
                pages += host_range.num_pages;
            }
        }
    }
    return pages * shard_view.page_size();
}

bool MeshCommandQueueBase::spans_hosts() const {
    const auto* ctx = distributed_context();
    return ctx != nullptr && *ctx->size() > 1;
}

bool MeshCommandQueueBase::event_completed(const MeshEvent& event) {
    if (!mesh_device_->impl().metal_context().rtoptions().get_fast_dispatch()) {
        return true;
    }
    const tt::TargetDevice target = get_target_device_type();
    if (target == tt::TargetDevice::Mock) {
        // Mock devices run nothing.
        return true;
    }
    if (target == tt::TargetDevice::Emule) {
        return EventQuery(event);
    }
    // Check local devices directly rather than walking event.impl().device_range(): held completion events always span
    // the whole mesh, some coordinates on a multi-host mesh are remote, and MeshDevice::reshape() swaps the view's
    // coordinate space while preserving the local Device* set.
    const uint32_t cq_id = event.impl().mesh_cq_id();
    const uint32_t event_id = event.impl().id();
    for (auto* device : mesh_device_->impl().get_devices()) {
        if (host_cq(*device, cq_id).last_completed_event() < event_id) {
            return false;
        }
    }
    return true;
}

void MeshCommandQueueBase::hold_until_complete(
    SubDeviceId sub_device_id, program_cache::detail::CachedProgramFactory&& owner) {
    auto lock = lock_api_function_();
    held_workloads_.push_back(
        HeldWorkload{.seq = ++held_seq_, .sub_device_id = sub_device_id, .owner = std::move(owner)});
    ++uncached_dispatches_since_reclaim_;
}

void MeshCommandQueueBase::release_completed_workloads() {
    ReleasedWorkloads released;
    if (!spans_hosts()) {
        auto lock = lock_api_function_();
        if (!held_workloads_.empty()) {
            release_held_workloads_nolock(released);
            maybe_warn_held_workload_pressure_nolock();
        }
        return;
    }

    const multihost::DistributedContext* ctx = nullptr;
    DispatchArray<std::uint64_t> local_watermarks{};
    {
        auto lock = lock_api_function_();
        if (uncached_dispatches_since_reclaim_ < k_cross_host_reclaim_interval) {
            return;
        }
        uncached_dispatches_since_reclaim_ = 0;
        ctx = distributed_context();
        TT_FATAL(
            ctx != nullptr,
            "MeshDevice {} CQ {}: spans_hosts() is true but distributed_context() is null.",
            mesh_device_->id(),
            id_);
        compute_local_watermarks_nolock(ttsl::Span<std::uint64_t>(local_watermarks));
    }

    DispatchArray<std::uint64_t> global_watermarks{};
    ctx->all_reduce(
        ttsl::Span<std::uint64_t>(local_watermarks),
        ttsl::Span<std::uint64_t>(global_watermarks),
        multihost::ReduceOp::MIN);

    {
        auto lock = lock_api_function_();
        detach_up_to_watermarks_nolock(released, ttsl::Span<const std::uint64_t>(global_watermarks));
        maybe_warn_held_workload_pressure_nolock();
    }
}

void MeshCommandQueueBase::compute_local_watermarks_nolock(ttsl::Span<std::uint64_t> local_watermarks) {
    // Initialize every sub-device to the current `held_seq_` snapshot rather than UINT64_MAX so any newer workload
    // pushed while api_mutex_ is unlocked during all_reduce has seq > held_seq_ and cannot be detached early.
    std::fill(local_watermarks.begin(), local_watermarks.end(), held_seq_);
    for (const HeldWorkload& h : held_workloads_) {
        const std::size_t sd_idx = *h.sub_device_id;
        TT_FATAL(
            sd_idx < local_watermarks.size(),
            "MeshDevice {} CQ {}: held workload sub-device ID {} exceeds max sub-devices ({}).",
            mesh_device_->id(),
            id_,
            sd_idx,
            local_watermarks.size());
        if (local_watermarks[sd_idx] < h.seq) {
            continue;
        }
        if (!h.completion.has_value() || !this->event_completed(*h.completion)) {
            local_watermarks[sd_idx] = h.seq > 0 ? h.seq - 1 : 0;
        }
    }
}

void MeshCommandQueueBase::detach_up_to_watermarks_nolock(
    ReleasedWorkloads& released, ttsl::Span<const std::uint64_t> global_watermarks) {
    std::size_t kept = 0;
    for (std::size_t i = 0; i < held_workloads_.size(); ++i) {
        auto& h = held_workloads_[i];
        const std::size_t sd_idx = *h.sub_device_id;
        if (sd_idx < global_watermarks.size() && h.seq <= global_watermarks[sd_idx]) {
            released.owners_.push_back(std::move(h.owner));
        } else {
            if (kept != i) {
                held_workloads_[kept] = std::move(h);
            }
            ++kept;
        }
    }
    held_workloads_.erase(held_workloads_.begin() + static_cast<std::ptrdiff_t>(kept), held_workloads_.end());
}

void MeshCommandQueueBase::maybe_warn_held_workload_pressure_nolock() {
    const std::size_t count = held_workloads_.size();
    if (count < k_held_workload_warning_threshold) {
        next_pressure_warning_count_ = 0;
        return;
    }
    const std::size_t threshold = std::max(k_held_workload_warning_threshold, next_pressure_warning_count_);
    if (count < threshold) {
        return;
    }
    log_warning(
        tt::LogMetal,
        "MeshDevice {} CQ {} still holds {} uncached workloads after reclamation (program cache disabled); "
        "completed workloads are reclaimed automatically on subsequent dispatches or Finish()/Synchronize().",
        mesh_device_->id(),
        id_,
        count);
    constexpr std::size_t k_half_max = std::numeric_limits<std::size_t>::max() / 2;
    next_pressure_warning_count_ = count <= k_half_max ? count * 2 : std::numeric_limits<std::size_t>::max();
}

std::size_t MeshCommandQueueBase::num_held_workloads() const {
    auto lock = lock_api_function_();
    return held_workloads_.size();
}

void MeshCommandQueueBase::take_held_workloads_nolock(ReleasedWorkloads& into) {
    take_held_workloads_nolock(into.owners_);
}

void MeshCommandQueueBase::take_held_workloads_nolock(std::vector<program_cache::detail::CachedProgramFactory>& into) {
    for (auto& h : held_workloads_) {
        into.push_back(std::move(h.owner));
    }
    held_workloads_.clear();
    uncached_dispatches_since_reclaim_ = 0;
    next_pressure_warning_count_ = 0;
}

void MeshCommandQueueBase::wait_for_held_workloads_nolock() { this->finish_nolock(); }

MeshEvent MeshCommandQueueBase::enqueue_held_completion_event_nolock(SubDeviceId sub_device_id) {
    const std::array sub_device_ids{sub_device_id};
    return this->enqueue_record_event_to_host_nolock(sub_device_ids);
}

void MeshCommandQueueBase::record_held_completions_nolock(SubDeviceId sub_device_id) {
    const auto unrecorded = [&](const HeldWorkload& h) {
        return h.sub_device_id == sub_device_id && !h.completion.has_value();
    };
    if (std::none_of(held_workloads_.begin(), held_workloads_.end(), unrecorded)) {
        return;
    }
    const MeshEvent completion = this->enqueue_held_completion_event_nolock(sub_device_id);
    for (auto& h : held_workloads_) {
        if (unrecorded(h)) {
            h.completion = completion;
        }
    }
}

void MeshCommandQueueBase::release_held_workloads_nolock(
    ReleasedWorkloads& released, ttsl::Span<const SubDeviceId> finished_sub_device_ids) {
    // Releasing on completion would free, and so let later allocations reuse, at different points on different hosts.
    const bool release_on_completion = !spans_hosts();
    std::size_t kept = 0;
    for (std::size_t i = 0; i < held_workloads_.size(); ++i) {
        auto& h = held_workloads_[i];
        const bool finished =
            std::find(finished_sub_device_ids.begin(), finished_sub_device_ids.end(), h.sub_device_id) !=
            finished_sub_device_ids.end();
        const bool completed =
            release_on_completion && h.completion.has_value() && this->event_completed(*h.completion);
        if (finished || completed) {
            released.owners_.push_back(std::move(h.owner));
        } else {
            if (kept != i) {
                held_workloads_[kept] = std::move(h);
            }
            ++kept;
        }
    }
    held_workloads_.erase(held_workloads_.begin() + static_cast<std::ptrdiff_t>(kept), held_workloads_.end());
    if (held_workloads_.empty()) {
        uncached_dispatches_since_reclaim_ = 0;
    }
    if (held_workloads_.size() < k_held_workload_warning_threshold) {
        next_pressure_warning_count_ = 0;
    }
}

bool MeshCommandQueueBase::should_pin_write(
    const MeshBuffer& /*buffer*/, size_t local_bytes, size_t /*max_shard_bytes*/) const {
    return local_bytes > pinned_upload::k_pin_write_threshold_bytes;
}

tt::TargetDevice MeshCommandQueueBase::get_target_device_type() const {
    return tt::tt_metal::MetalContext::instance(this->device()->impl().get_context_id())
        .get_cluster()
        .get_target_device_type();
}

bool MeshCommandQueueBase::runs_dispatch_firmware() const {
    return tt::tt_metal::MetalContext::instance(this->device()->impl().get_context_id())
        .get_cluster()
        .runs_dispatch_firmware();
}

void MeshCommandQueueBase::write_sharded_buffer(const MeshBuffer& buffer, const void* src) {
    auto global_buffer_shape = buffer.global_shard_spec().global_buffer_shape;

    auto shard_shape = buffer.physical_shard_shape();
    auto datum_size_bytes = buffer.datum_size_bytes();

    auto stride_size_bytes = datum_size_bytes * global_buffer_shape.width();
    auto single_read_size = datum_size_bytes * shard_shape.width();
    auto total_read_size_per_shard = single_read_size * shard_shape.height();

    auto num_shards_x = global_buffer_shape.width() / shard_shape.width();
    auto num_shards_y = global_buffer_shape.height() / shard_shape.height();

    uint32_t num_devices_x = buffer.device()->num_cols();
    uint32_t num_devices_y = buffer.device()->num_rows();

    uint32_t device_x = 0;
    uint32_t device_y = 0;
    std::vector<uint32_t> shard_data = std::vector<uint32_t>(total_read_size_per_shard / sizeof(uint32_t), 0);
    const auto& [height_replicated, width_replicated] = buffer.replicated_dims();
    for (std::size_t shard_y = 0; shard_y < num_shards_y; shard_y++) {
        for (std::size_t shard_x = 0; shard_x < num_shards_x; shard_x++) {
            auto read_offset = (shard_x * single_read_size) + (shard_y * stride_size_bytes * shard_shape.height());
            uint32_t size_to_read = total_read_size_per_shard;
            uint32_t local_offset = 0;
            while (size_to_read) {
                std::memcpy(
                    shard_data.data() + (local_offset * (single_read_size / sizeof(uint32_t))),
                    (uint8_t*)(src) + read_offset + (local_offset * stride_size_bytes),
                    single_read_size);
                size_to_read -= single_read_size;
                local_offset++;
            }

            if (height_replicated and width_replicated) {
                for (std::size_t replicated_device_x = 0; replicated_device_x < num_devices_x; replicated_device_x++) {
                    for (std::size_t replicated_device_y = 0; replicated_device_y < num_devices_y;
                         replicated_device_y++) {
                        this->write_shard_to_device(
                            buffer,
                            MeshCoordinate(replicated_device_y, replicated_device_x),
                            shard_data.data(),
                            /*region=*/std::nullopt);
                    }
                }
            } else if (height_replicated or width_replicated) {
                if (buffer.global_shard_spec().shard_orientation == ShardOrientation::ROW_MAJOR) {
                    for (auto replicated_device_y = 0; replicated_device_y < num_devices_y; replicated_device_y++) {
                        this->write_shard_to_device(
                            buffer,
                            MeshCoordinate(replicated_device_y, device_x),
                            shard_data.data(),
                            /*region=*/std::nullopt);
                    }
                    device_x++;
                } else {
                    for (auto replicated_device_x = 0; replicated_device_x < num_devices_x; replicated_device_x++) {
                        this->write_shard_to_device(
                            buffer,
                            MeshCoordinate(device_y, replicated_device_x),
                            shard_data.data(),
                            /*region=*/std::nullopt);
                    }
                    device_y++;
                }
            } else {
                this->write_shard_to_device(
                    buffer, MeshCoordinate(device_y, device_x), shard_data.data(), /*region=*/std::nullopt);
                if (buffer.global_shard_spec().shard_orientation == ShardOrientation::ROW_MAJOR) {
                    if (++device_x == num_devices_x) {
                        device_x = 0;
                        ++device_y;
                    }
                } else {
                    if (++device_y == num_devices_y) {
                        device_y = 0;
                        ++device_x;
                    }
                }
            }
        }
    }
}

void MeshCommandQueueBase::read_sharded_buffer(MeshBuffer& buffer, void* dst) {
    const auto& [height_replicated, width_replicated] = buffer.replicated_dims();
    TT_FATAL(
        not(height_replicated or width_replicated), "Cannot read a MeshBuffer that is replicated along any dimension.");
    auto global_buffer_shape = buffer.global_shard_spec().global_buffer_shape;
    auto shard_shape = buffer.physical_shard_shape();
    auto datum_size_bytes = buffer.datum_size_bytes();

    const auto stride_size_bytes = datum_size_bytes * global_buffer_shape.width();
    const auto single_write_size = datum_size_bytes * shard_shape.width();
    const uint64_t total_write_size_per_shard = single_write_size * shard_shape.height();
    auto num_shards_x = global_buffer_shape.width() / shard_shape.width();
    auto num_shards_y = global_buffer_shape.height() / shard_shape.height();
    uint32_t num_devices_x = buffer.device()->num_cols();
    uint32_t num_devices_y = buffer.device()->num_rows();

    uint32_t device_x = 0;
    uint32_t device_y = 0;

    std::vector<uint32_t> shard_data = std::vector<uint32_t>(total_write_size_per_shard / sizeof(uint32_t), 0);
    this->prepare_shard_reads();
    for (std::size_t shard_y = 0; shard_y < num_shards_y; shard_y++) {
        for (std::size_t shard_x = 0; shard_x < num_shards_x; shard_x++) {
            std::unordered_map<IDevice*, uint32_t> num_txns_per_device = {};
            this->read_shard_from_device(
                buffer,
                MeshCoordinate(device_y, device_x),
                shard_data.data(),
                /*pinned_memory=*/nullptr,
                /*region=*/std::nullopt,
                num_txns_per_device);
            this->submit_memcpy_request(num_txns_per_device, true);
            uint64_t write_offset =
                (shard_x * single_write_size) + (shard_y * stride_size_bytes * shard_shape.height());
            uint64_t size_to_write = total_write_size_per_shard;
            uint32_t local_offset = 0;
            while (size_to_write) {
                std::memcpy(
                    (uint8_t*)(dst) + write_offset + (local_offset * stride_size_bytes),
                    shard_data.data() + (local_offset * (single_write_size / sizeof(uint32_t))),
                    single_write_size);
                local_offset++;
                size_to_write -= single_write_size;
            }
            if (buffer.global_shard_spec().shard_orientation == ShardOrientation::ROW_MAJOR) {
                if (++device_x == num_devices_x) {
                    device_x = 0;
                    ++device_y;
                }
            } else {
                if (++device_y == num_devices_y) {
                    device_y = 0;
                    ++device_x;
                }
            }
        }
    }
}

void MeshCommandQueueBase::enqueue_write_shard_to_sub_grid(
    const MeshBuffer& buffer,
    const void* host_data,
    const MeshCoordinateRange& device_range,
    bool blocking,
    std::optional<BufferRegion> region) {
    auto lock = lock_api_function_();
    // The graph-capture hook is per-thread (see GraphTracker's threading contract), and the shard
    // writes below run on dispatch_thread_pool_ workers, which never see it. So decide here, on the
    // calling thread: under a NO_DISPATCH capture the buffer's allocation was intercepted and given
    // the placeholder address 0, and letting a worker write it would put the data at address 0 of
    // every bank -- for an L1 buffer, over the firmware and mailboxes, which wedges the device.
    if (tt::tt_metal::GraphTracker::instance().hook_write_to_device(&buffer)) {
        return;
    }
    ScopedTransferStats transfer_stats(*this, HostTransferCategory::BufferWriteFastDispatch, device_range);
    if (buffer.global_layout() == MeshBufferLayout::REPLICATED) {
        // Multi-Threaded writes supported for Replicated buffers.
        // Currently not supported when doing TT-Mesh Native sharding, since we
        // rely on TTNN to perform sharding and call enqueue_write_shards
        std::vector<MeshCoordinate> coords;
        std::vector<uint32_t> device_ids;
        for (const auto& coord : device_range) {
            if (mesh_device_->impl().is_local(coord)) {
                coords.push_back(coord);
                device_ids.push_back(mesh_device_->impl().get_device(coord)->id());
            }
        }
        dispatch_thread_pool_->parallel_for(device_ids, [this, &buffer, host_data, &region, &coords](size_t i) {
            this->write_shard_to_device(buffer, coords[i], host_data, region, {}, nullptr);
        });
    } else {
        this->write_sharded_buffer(buffer, host_data);
    }
    transfer_stats.close();

    if (blocking) {
        this->finish_nolock();
    }
}

void MeshCommandQueueBase::enqueue_write_mesh_buffer(
    const std::shared_ptr<MeshBuffer>& buffer, const void* host_data, bool blocking) {
    MeshCoordinateRange mesh_device_extent(buffer->device()->shape());
    this->enqueue_write_shard_to_sub_grid(*buffer, host_data, mesh_device_extent, blocking);
}

void MeshCommandQueueBase::enqueue_read_mesh_buffer(
    void* host_data, const std::shared_ptr<MeshBuffer>& buffer, bool blocking) {
    TT_FATAL(
        (buffer->global_layout() == MeshBufferLayout::SHARDED) || (buffer->device()->num_devices() == 1),
        "Can only read a Sharded MeshBuffer from a MeshDevice or a Replicated MeshBuffer from a Unit-Mesh.");
    TT_FATAL(
        blocking, "Non-Blocking reads are not supported through {}. Use enqueue_read_shards_instead.", __FUNCTION__);
    if (buffer->global_layout() == MeshBufferLayout::SHARDED) {
        auto lock = lock_api_function_();
        ScopedTransferStats transfer_stats(*this, HostTransferCategory::BufferReadFastDispatch, std::nullopt);
        this->read_sharded_buffer(*buffer, host_data);
    } else {
        std::vector<ShardDataTransfer> shard_data_transfers = {
            ShardDataTransfer{MeshCoordinate::zero_coordinate(buffer->device()->shape().dims())}.host_data(host_data)};
        // enqueue_read_shards will call lock_api_function_(), no need to call it here
        this->enqueue_read_shards(shard_data_transfers, buffer, blocking);
    }
}

void MeshCommandQueueBase::enqueue_write_shards_nolock(
    MeshBuffer& buffer,
    const std::vector<ShardDataTransfer>& shard_data_transfers,
    bool blocking,
    const tt::tt_metal::CoreRangeSet* logical_core_filter) {
    // TODO: #17215 - this API is used by TTNN, as it currently implements rich ND sharding API for multi-devices.
    // In the long run, the multi-device sharding API in Metal will change, and this will most likely be replaced.

    // Same as enqueue_write_shard_to_sub_grid: the graph-capture hook is per-thread, and the shard
    // writes below run on dispatch_thread_pool_ workers, so check it on the calling thread.
    if (tt::tt_metal::GraphTracker::instance().hook_write_to_device(&buffer)) {
        return;
    }
    ScopedTransferStats transfer_stats(
        *this, HostTransferCategory::BufferWriteFastDispatch, shard_device_range(shard_data_transfers));

    // Track if any transfer actually used pinned memory
    std::atomic<bool> any_pinned_used = false;

    auto dispatch_lambda =
        [&shard_data_transfers, &buffer, &any_pinned_used, logical_core_filter, this](uint32_t shard_idx) {
            const auto& shard_data_transfer = shard_data_transfers[shard_idx];
            bool pinned_used = this->write_shard_to_device(
                buffer,
                shard_data_transfer.shard_coord(),
                shard_data_transfer.host_data(),
                shard_data_transfer.region(),
                {},
                experimental::ShardDataTransferGetPinnedMemory(shard_data_transfer),
                logical_core_filter,
                experimental::ShardDataTransferGetHostPageStride(shard_data_transfer));
            if (pinned_used) {
                any_pinned_used.store(true, std::memory_order_relaxed);
            }
        };

    std::vector<uint32_t> local_shards;
    std::vector<uint32_t> device_ids;
    for (std::size_t shard_idx = 0; shard_idx < shard_data_transfers.size(); shard_idx++) {
        const auto& shard_data_transfer = shard_data_transfers[shard_idx];
        const uint64_t host_page_stride = experimental::ShardDataTransferGetHostPageStride(shard_data_transfer);
        TT_FATAL(
            host_page_stride == 0 || (!is_sharded(buffer.device_local_config().sharding_args.buffer_layout()) &&
                                      experimental::ShardDataTransferGetPinnedMemory(shard_data_transfer) == nullptr &&
                                      host_page_stride >= buffer.page_size()),
            "A host page stride is supported for unpinned writes to interleaved buffers, and must be at least the page "
            "size {}; got {}",
            buffer.page_size(),
            host_page_stride);
        auto shard_coord = shard_data_transfer.shard_coord();
        if (mesh_device_->impl().is_local(shard_coord)) {
            local_shards.push_back(static_cast<uint32_t>(shard_idx));
            device_ids.push_back(mesh_device_->impl().get_device(shard_coord)->id());
        }
    }
    dispatch_thread_pool_->parallel_for(
        device_ids, [&dispatch_lambda, &local_shards](size_t i) { dispatch_lambda(local_shards[i]); });

    if (any_pinned_used.load(std::memory_order_relaxed)) {
        this->invalidate_prefetcher_cache_after_pinned_write();
    }
    transfer_stats.close();

    if (blocking) {
        this->finish_nolock();
    } else if (any_pinned_used.load(std::memory_order_relaxed)) {
        // If any transfer used pinned memory, add barrier event to all pinned memory objects
        auto event = this->enqueue_record_event_to_host_nolock();
        for (const auto& shard_data_transfer : shard_data_transfers) {
            if (mesh_device_->is_local(shard_data_transfer.shard_coord())) {
                auto pinned_memory = experimental::ShardDataTransferGetPinnedMemory(shard_data_transfer);
                if (pinned_memory) {
                    pinned_memory->add_barrier_event(event);
                }
            }
        }
    }
}

void MeshCommandQueueBase::enqueue_write_shards(
    const std::shared_ptr<MeshBuffer>& mesh_buffer,
    const std::vector<ShardDataTransfer>& shard_data_transfers,
    bool blocking) {
    auto lock = lock_api_function_();
    this->enqueue_write_shards_nolock(*mesh_buffer, shard_data_transfers, blocking, nullptr);
}

void MeshCommandQueueBase::enqueue_write(
    const std::shared_ptr<MeshBuffer>& mesh_buffer, const DistributedHostBuffer& host_buffer, bool blocking) {
    this->enqueue_write_with_core_filter(*mesh_buffer, host_buffer, blocking, nullptr);
}

void MeshCommandQueueBase::enqueue_write_with_core_filter(
    MeshBuffer& mesh_buffer,
    const DistributedHostBuffer& host_buffer,
    bool blocking,
    const tt::tt_metal::CoreRangeSet* logical_core_filter) {
    auto lock = lock_api_function_();
    // Iterate over global coordinates; skip host-remote coordinates, as per `host_buffer` configuration.
    std::vector<ShardDataTransfer> shard_data_transfers;
    shard_data_transfers.reserve(host_buffer.shard_coords().size());
    for (const auto& host_buffer_coord : host_buffer.shard_coords()) {
        auto buf = host_buffer.get_shard(host_buffer_coord);
        if (buf.has_value()) {
            auto shard_data_transfer = ShardDataTransfer{MeshCoordinate(host_buffer_coord)}
                                           .host_data(buf->view_bytes().data())
                                           .region(BufferRegion(0, buf->view_bytes().size()));
            experimental::ShardDataTransferSetPinnedMemory(
                shard_data_transfer, experimental::HostBufferGetPinnedMemory(*buf));
            shard_data_transfers.push_back(std::move(shard_data_transfer));
        }
    }

    this->enqueue_write_shards_nolock(mesh_buffer, shard_data_transfers, blocking, logical_core_filter);
}

void MeshCommandQueueBase::enqueue_read_shards_nolock(
    const std::vector<ShardDataTransfer>& shard_data_transfers,
    const std::shared_ptr<MeshBuffer>& buffer,
    bool blocking,
    std::vector<MemoryPin> memory_pins) {
    // TODO: #17215 - this API is used by TTNN, as it currently implements rich ND sharding API for multi-devices.
    // In the long run, the multi-device sharding API in Metal will change, and this will most likely be replaced.

    // Same as enqueue_write_shard_to_sub_grid: the graph-capture hook is per-thread, and sharded
    // reads below run on dispatch_thread_pool_ workers, so check it on the calling thread.
    if (tt::tt_metal::GraphTracker::instance().hook_read_from_device(buffer.get())) {
        return;
    }
    ScopedTransferStats transfer_stats(
        *this, HostTransferCategory::BufferReadFastDispatch, shard_device_range(shard_data_transfers));

    // A sharded read issues a command sequence per core; an interleaved one issues one per device, too few to pay for
    // the workers on small meshes.
    const bool fan_out = is_sharded(buffer->device_local_config().sharding_args.buffer_layout());
    bool has_pinned_memory = false;
    std::vector<uint32_t> local_shards;
    local_shards.reserve(shard_data_transfers.size());
    std::vector<uint32_t> device_ids;
    for (std::size_t shard_idx = 0; shard_idx < shard_data_transfers.size(); shard_idx++) {
        const auto& shard_data_transfer = shard_data_transfers[shard_idx];
        TT_FATAL(
            experimental::ShardDataTransferGetHostPageStride(shard_data_transfer) == 0,
            "A host page stride is supported for writes only");
        if (mesh_device_->impl().is_local(shard_data_transfer.shard_coord())) {
            has_pinned_memory =
                has_pinned_memory || experimental::ShardDataTransferGetPinnedMemory(shard_data_transfer) != nullptr;
            local_shards.push_back(static_cast<uint32_t>(shard_idx));
            if (fan_out) {
                device_ids.push_back(mesh_device_->impl().get_device(shard_data_transfer.shard_coord())->id());
            }
        }
    }
    if (!local_shards.empty()) {
        this->prepare_shard_reads();
    }

    const auto read_shard = [this, &shard_data_transfers, &buffer](
                                uint32_t shard_idx, std::unordered_map<IDevice*, uint32_t>& num_txns) {
        const auto& shard_data_transfer = shard_data_transfers[shard_idx];
        this->read_shard_from_device(
            *buffer,
            shard_data_transfer.shard_coord(),
            shard_data_transfer.host_data(),
            experimental::ShardDataTransferGetPinnedMemory(shard_data_transfer),
            shard_data_transfer.region(),
            num_txns);
    };
    std::unordered_map<IDevice*, uint32_t> num_txns_per_device = {};
    if (fan_out) {
        // One count per call, so that the workers don't share a map.
        std::vector<std::unordered_map<IDevice*, uint32_t>> num_txns_per_call(local_shards.size());
        dispatch_thread_pool_->parallel_for(device_ids, [&read_shard, &local_shards, &num_txns_per_call](size_t i) {
            read_shard(local_shards[i], num_txns_per_call[i]);
        });
        for (const auto& num_txns : num_txns_per_call) {
            for (const auto& [device, count] : num_txns) {
                num_txns_per_device[device] += count;
            }
        }
    } else {
        for (uint32_t shard_idx : local_shards) {
            read_shard(shard_idx, num_txns_per_device);
        }
    }
    // With stats on, the end event has to be issued before the wait.
    const bool wait_after_stats = blocking && host_transfer_stats_->enabled();
    this->submit_memcpy_request(num_txns_per_device, blocking && !wait_after_stats, std::move(memory_pins));
    transfer_stats.close();
    if (wait_after_stats) {
        this->finish_nolock();
    }

    if (!blocking && has_pinned_memory) {
        auto event = this->enqueue_record_event_to_host_nolock();
        for (const auto& shard_data_transfer : shard_data_transfers) {
            if (mesh_device_->is_local(shard_data_transfer.shard_coord())) {
                auto pinned_memory = experimental::ShardDataTransferGetPinnedMemory(shard_data_transfer);
                if (pinned_memory != nullptr) {
                    pinned_memory->add_barrier_event(event);
                }
            }
        }
    }
}

void MeshCommandQueueBase::enqueue_read_shards(
    const std::vector<ShardDataTransfer>& shard_data_transfers,
    const std::shared_ptr<MeshBuffer>& mesh_buffer,
    bool blocking) {
    auto lock = lock_api_function_();
    this->enqueue_read_shards_nolock(shard_data_transfers, mesh_buffer, blocking);
}

void MeshCommandQueueBase::enqueue_read(
    const std::shared_ptr<MeshBuffer>& buffer,
    DistributedHostBuffer& host_buffer,
    const std::optional<std::unordered_set<MeshCoordinate>>& shards,
    bool blocking) {
    auto lock = lock_api_function_();
    std::vector<ShardDataTransfer> shard_data_transfers;
    shard_data_transfers.reserve(buffer->device()->shape().mesh_size());
    // For non-blocking reads, capture a MemoryPin for each shard so the host
    // buffer stays alive until the async reader thread finishes the memcpy
    // (fixes use-after-free, issue #43638). For blocking reads finish_nolock()
    // ensures the copy is complete before we return, so no pin is needed.
    std::vector<MemoryPin> memory_pins;
    if (!blocking) {
        memory_pins.reserve(buffer->device()->shape().mesh_size());
    }
    for (const auto& coord : MeshCoordinateRange(buffer->device()->shape())) {
        if (shards.has_value() && !shards->contains(coord)) {
            continue;
        }

        auto buf = host_buffer.get_shard(coord);
        if (buf.has_value()) {
            if (!blocking) {
                memory_pins.push_back(buf->pin());
            }
            auto xfer = ShardDataTransfer{coord}
                            .host_data(buf->view_bytes().data())
                            .region(BufferRegion(0, buf->view_bytes().size()));
            experimental::ShardDataTransferSetPinnedMemory(xfer, experimental::HostBufferGetPinnedMemory(*buf));
            shard_data_transfers.push_back(std::move(xfer));
        }
    }

    this->enqueue_read_shards_nolock(shard_data_transfers, buffer, blocking, std::move(memory_pins));
}

}  // namespace tt::tt_metal::distributed
