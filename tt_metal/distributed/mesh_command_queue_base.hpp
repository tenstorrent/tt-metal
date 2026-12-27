// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tt-metalium/execution/mesh_command_queue.hpp"

#include <tt-metalium/experimental/core_subset_write/mesh_command_queue.hpp>

#include "tt_metal/impl/dispatch/host_transfer_stats.hpp"
#include "tt_metal/impl/threading/thread_pool.hpp"
#include "tt_target_device.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <functional>
#include <utility>
#include <vector>

namespace tt::tt_metal::program_cache::detail {
struct CachedProgramFactory;
}  // namespace tt::tt_metal::program_cache::detail

namespace tt::tt_metal::distributed {

namespace multihost {
class DistributedContext;
}  // namespace multihost

// Holds detached CachedProgramFactory owners so they can be destroyed after releasing lock_api_function_().
class ReleasedWorkloads {
public:
    ReleasedWorkloads();
    ~ReleasedWorkloads();
    ReleasedWorkloads(ReleasedWorkloads&&) noexcept;
    ReleasedWorkloads& operator=(ReleasedWorkloads&&) noexcept;
    ReleasedWorkloads(const ReleasedWorkloads&) = delete;
    ReleasedWorkloads& operator=(const ReleasedWorkloads&) = delete;

    bool empty() const noexcept;
    void clear() noexcept;

private:
    friend class MeshCommandQueueBase;
    std::vector<program_cache::detail::CachedProgramFactory> owners_;
};

// Identifies one L1 location on one device of the mesh: (mesh coord, virtual
// core, device address). Used by per-core enqueue APIs.
struct DeviceMemoryAddress {
    MeshCoordinate device_coord;
    CoreCoord virtual_core_coord;
    DeviceAddr address{};
};

class MeshCommandQueueBase : public MeshCommandQueue {
protected:
    std::shared_ptr<ThreadPool>
        dispatch_thread_pool_;  // Thread pool used to dispatch to the Mesh (used by main thread)
    std::function<std::lock_guard<std::mutex>()> lock_api_function_;

    // Helper functions for reading and writing individual shards
    // Returns true if pinned memory was used for the transfer
    virtual bool write_shard_to_device(
        const MeshBuffer& buffer,
        const MeshCoordinate& device_coord,
        const void* src,
        const std::optional<BufferRegion>& region,
        ttsl::Span<const SubDeviceId> sub_device_ids = {},
        std::shared_ptr<experimental::PinnedMemory> pinned_memory = nullptr,
        const tt::tt_metal::CoreRangeSet* logical_core_filter = nullptr,
        uint64_t host_page_stride = 0) = 0;
    virtual void read_shard_from_device(
        const MeshBuffer& buffer,
        const MeshCoordinate& device_coord,
        void* dst,
        std::shared_ptr<experimental::PinnedMemory> pinned_memory,
        const std::optional<BufferRegion>& region,
        std::unordered_map<IDevice*, uint32_t>& num_txns_per_device,
        ttsl::Span<const SubDeviceId> sub_device_ids = {}) = 0;
    virtual void submit_memcpy_request(
        std::unordered_map<IDevice*, uint32_t>& num_txns_per_device,
        bool blocking,
        std::vector<MemoryPin> memory_pins = {}) = 0;
    // Must be called with lock_api_function_() held.
    virtual void finish_nolock(ttsl::Span<const SubDeviceId> sub_device_ids = {}) = 0;
    virtual MeshEvent enqueue_record_event_to_host_nolock(
        ttsl::Span<const SubDeviceId> sub_device_ids = {},
        const std::optional<MeshCoordinateRange>& device_range = std::nullopt) = 0;
    virtual void invalidate_prefetcher_cache_after_pinned_write() {}
    // Runs on the calling thread before read_shard_from_device calls, which may run on dispatch_thread_pool_ workers.
    virtual void prepare_shard_reads() {}

    tt::TargetDevice get_target_device_type() const;
    bool runs_dispatch_firmware() const;

    // Host transfer stats (TT_METAL_HOST_TRANSFER_STATS). Each transfer API call is one transfer.
    // Open and close the transfer of one API call while stats are on, for queues whose transfers finish after the
    // call returns. Only the fast dispatch queue overrides them, so callers pass fast dispatch categories. Called with
    // lock_api_function_() held, so the transfers of one queue never overlap. end_transfer_stats is called after the
    // transfer's commands are issued and before a blocking call waits for them. Both get the devices (the whole mesh
    // when `device_range` is empty) and sub-devices the transfer uses: waiting on others could wait on work that is
    // itself waiting on the transfer.
    virtual void begin_transfer_stats(
        HostTransferCategory /*category*/,
        const std::optional<MeshCoordinateRange>& /*device_range*/,
        ttsl::Span<const SubDeviceId> /*sub_device_ids*/) {}
    virtual void end_transfer_stats(
        HostTransferCategory /*category*/,
        uint64_t /*bytes*/,
        const std::optional<MeshCoordinateRange>& /*device_range*/,
        ttsl::Span<const SubDeviceId> /*sub_device_ids*/) {}
    // Adds one shard's bytes to the transfer open on this queue. Shard writes and reads call it once they are past
    // the checks that skip the transfer.
    void count_transfer_bytes(uint64_t bytes) {
        if (host_transfer_stats_->enabled()) {
            transfer_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        }
    }
    // Bytes a shard write copies from host: with a core filter, only the pages bound for cores in it.
    static uint64_t host_bytes_written(
        Buffer& shard_view, uint64_t region_size, const tt::tt_metal::CoreRangeSet* logical_core_filter);

    // Covers the transfer of one API call while stats are on: begin_transfer_stats on construction and
    // end_transfer_stats with the counted bytes, plus `bytes`, on close() or destruction.
    class ScopedTransferStats {
    public:
        ScopedTransferStats(
            MeshCommandQueueBase& cq,
            HostTransferCategory category,
            std::optional<MeshCoordinateRange> device_range,
            ttsl::Span<const SubDeviceId> sub_device_ids = {},
            uint64_t bytes = 0);
        ~ScopedTransferStats();
        void close();

        ScopedTransferStats(const ScopedTransferStats&) = delete;
        ScopedTransferStats& operator=(const ScopedTransferStats&) = delete;
        ScopedTransferStats(ScopedTransferStats&&) = delete;
        ScopedTransferStats& operator=(ScopedTransferStats&&) = delete;

    private:
        MeshCommandQueueBase* cq_ = nullptr;
        HostTransferCategory category_;
        std::optional<MeshCoordinateRange> device_range_;
        ttsl::Span<const SubDeviceId> sub_device_ids_;
        uint64_t bytes_;
    };

    HostTransferStats* host_transfer_stats_;

private:
    std::atomic<uint64_t> transfer_bytes_{0};

    // Helper functions for read and write entire Sharded-MeshBuffers
    void write_sharded_buffer(const MeshBuffer& buffer, const void* src);
    void read_sharded_buffer(MeshBuffer& buffer, void* dst);

    // Must be called with lock_api_function_() held.
    void enqueue_read_shards_nolock(
        const std::vector<ShardDataTransfer>& shard_data_transfers,
        const std::shared_ptr<MeshBuffer>& mesh_buffer,
        bool blocking,
        std::vector<MemoryPin> memory_pins = {});
    // Must be called with lock_api_function_() held.
    void enqueue_write_shards_nolock(
        MeshBuffer& mesh_buffer,
        const std::vector<ShardDataTransfer>& shard_data_transfers,
        bool blocking,
        const tt::tt_metal::CoreRangeSet* logical_core_filter = nullptr);

    void enqueue_write_with_core_filter(
        MeshBuffer& mesh_buffer,
        const DistributedHostBuffer& host_buffer,
        bool blocking,
        const tt::tt_metal::CoreRangeSet* logical_core_filter);

    friend void tt::tt_metal::experimental::core_subset_write::enqueue_write(
        tt::tt_metal::distributed::MeshCommandQueue& cq,
        tt::tt_metal::distributed::MeshBuffer& mesh_buffer,
        const tt::tt_metal::DistributedHostBuffer& host_buffer,
        bool blocking,
        const tt::tt_metal::CoreRangeSet& logical_core_filter);

    // Workloads held until the device has finished them (hold_until_complete). Guarded by lock_api_function_():
    // finish() releases them, and Synchronize() may finish another thread's command queue.
    struct HeldWorkload;
    std::vector<HeldWorkload> held_workloads_;
    std::uint64_t held_seq_ = 0;
    std::uint64_t uncached_dispatches_since_reclaim_ = 0;
    std::size_t next_pressure_warning_count_ = 0;

public:
    MeshCommandQueueBase(
        MeshDevice* mesh_device,
        uint32_t id,
        std::shared_ptr<ThreadPool> dispatch_thread_pool,
        std::function<std::lock_guard<std::mutex>()> lock_api_function);
    ~MeshCommandQueueBase() override;

    // Whether a tensor upload into `buffer` should pin its host buffers instead of copying them. local_bytes sums the
    // shards this host writes and max_shard_bytes is the largest of them.
    virtual bool should_pin_write(const MeshBuffer& buffer, size_t local_bytes, size_t max_shard_bytes) const;

    // While one is alive, buffer writes made on this thread count as kernel binary uploads in host transfer stats.
    class ScopedProgramBinaryUpload {
    public:
        ScopedProgramBinaryUpload() : previous_(std::exchange(active_, true)) {}
        ~ScopedProgramBinaryUpload() { active_ = previous_; }
        static bool active() { return active_; }

        ScopedProgramBinaryUpload(const ScopedProgramBinaryUpload&) = delete;
        ScopedProgramBinaryUpload& operator=(const ScopedProgramBinaryUpload&) = delete;
        ScopedProgramBinaryUpload(ScopedProgramBinaryUpload&&) = delete;
        ScopedProgramBinaryUpload& operator=(ScopedProgramBinaryUpload&&) = delete;

    private:
        inline static thread_local bool active_ = false;
        bool previous_;
    };

    void enqueue_write_shard_to_sub_grid(
        const MeshBuffer& buffer,
        const void* host_data,
        const MeshCoordinateRange& device_range,
        bool blocking,
        std::optional<BufferRegion> region = std::nullopt) override;
    void enqueue_write_mesh_buffer(
        const std::shared_ptr<MeshBuffer>& buffer, const void* host_data, bool blocking) override;
    void enqueue_write_shards(
        const std::shared_ptr<MeshBuffer>& mesh_buffer,
        const std::vector<ShardDataTransfer>& shard_data_transfers,
        bool blocking) override;
    void enqueue_write(
        const std::shared_ptr<MeshBuffer>& mesh_buffer,
        const DistributedHostBuffer& host_buffer,
        bool blocking) override;

    // MeshBuffer Read APIs
    void enqueue_read_mesh_buffer(void* host_data, const std::shared_ptr<MeshBuffer>& buffer, bool blocking) override;
    void enqueue_read_shards(
        const std::vector<ShardDataTransfer>& shard_data_transfers,
        const std::shared_ptr<MeshBuffer>& mesh_buffer,
        bool blocking) override;
    void enqueue_read(
        const std::shared_ptr<MeshBuffer>& mesh_buffer,
        DistributedHostBuffer& host_buffer,
        const std::optional<std::unordered_set<MeshCoordinate>>& shards,
        bool blocking) override;

    // Returns true if the CQ is in use (has had commands enqueued).
    virtual bool in_use() { return false; }

    // Resets this queue's dispatch state. `reset_launch_msg_state` additionally resets state that is shared
    // by all hardware CQs (the worker launch message ring buffer and the GO mailboxes), so exactly one CQ may
    // be given it, and only once every other CQ has been drained. The implementation drains the CQs that are
    // not given it, so callers must reset the CQs in order and pass it to the last one. Must be called with
    // the MeshDevice api lock held.
    virtual void reset_worker_state(
        bool reset_launch_msg_state,
        uint32_t num_sub_devices,
        const std::vector<std::pair<CoreRangeSet, uint32_t>>& core_go_message_mapping,
        ttsl::Span<const uint32_t> workers_per_sub_device) = 0;

    // Write `value` (a uint32 counter) to one L1 address on each of `targets`,
    // ordered after prior worker programs / buffer writes on this queue. Each
    // target's `address` is the full device destination. Must be called with the
    // MeshDevice api lock already held — unlike the other queue APIs this does NOT
    // re-lock, so the caller can keep the lock across the surrounding sequence (the
    // Tensor prefetcher's WaitForCq needs its counter bump, this write, and the wait it
    // queues to be atomic). Fast/slow dispatch perform the write; the dummy (inactive-rank)
    // queue is a no-op.
    virtual void enqueue_write_dram_core_counter(
        ttsl::Span<const DeviceMemoryAddress> targets,
        uint32_t value,
        bool blocking,
        ttsl::Span<const SubDeviceId> sub_device_ids = {}) = 0;

    virtual void wait_for_completion(bool) {}
    // May only be called after wait_for_completion has been called on both command queues on the device.
    virtual void finish_and_reset_in_use() {}
    // Rethrows an exception stored by the completion-queue reader thread, if any.
    virtual void throw_if_reader_failed() {}

    // See tt::tt_metal::internal::hold_until_complete and release_completed_workloads.
    void hold_until_complete(SubDeviceId sub_device_id, program_cache::detail::CachedProgramFactory&& owner);
    virtual void release_completed_workloads();
    std::size_t num_held_workloads() const;
    // Returns true if this queue currently holds any uncached workloads. Must be called with lock_api_function_() held.
    bool has_held_workloads_nolock() const { return !held_workloads_.empty(); }
    // Waits locally until this queue's devices have finished every workload enqueued on it across all sub-devices.
    // Must be called with lock_api_function_() held. Does not run a cross-host barrier.
    virtual void wait_for_held_workloads_nolock();
    // Detaches every held workload into `into` without waiting or freeing it. Must be called with lock_api_function_()
    // held; destroy `into` after unlocking.
    void take_held_workloads_nolock(ReleasedWorkloads& into);
    // At close, with lock_api_function_() held: moves every held workload into `into`, without waiting for it or
    // freeing it.
    void take_held_workloads_nolock(std::vector<program_cache::detail::CachedProgramFactory>& into);

protected:
    // Called with lock_api_function_() held, right before this queue enqueues an InFlight (FD) or SD workload on
    // `sub_device_id`. Records a completion event on that sub-device for held workloads on it without one yet.
    void record_held_completions_nolock(SubDeviceId sub_device_id);
    // Records a host-notify completion event on `sub_device_id` for internal held-workload tracking. Fast dispatch
    // overrides this to skip CQOwnerState::recorded_event() so internal events do not affect multi-CQ ownership.
    virtual MeshEvent enqueue_held_completion_event_nolock(SubDeviceId sub_device_id);
    // Called with lock_api_function_() held. Detaches held workloads on `finished_sub_device_ids` (and, on single-host,
    // any whose recorded completion has passed) into `released`, to be destroyed after unlocking.
    void release_held_workloads_nolock(
        ReleasedWorkloads& released, ttsl::Span<const SubDeviceId> finished_sub_device_ids = {});
    // Called with lock_api_function_() held. Fills `local_watermarks` (indexed by SubDeviceId) with each sub-device's
    // highest locally completed held-workload sequence number, bounded above by `held_seq_`.
    void compute_local_watermarks_nolock(ttsl::Span<std::uint64_t> local_watermarks);
    // Called with lock_api_function_() held. Detaches held workloads whose sequence number is at or below their
    // sub-device's entry in `global_watermarks` into `released`, to be destroyed after unlocking.
    void detach_up_to_watermarks_nolock(ReleasedWorkloads& released, ttsl::Span<const std::uint64_t> global_watermarks);
    // Called with lock_api_function_() held after a reclamation pass. Emits a rate-limited warning if held workloads
    // remain at or above the warning threshold.
    void maybe_warn_held_workload_pressure_nolock();
    // Whether the hosts of this mesh allocate in lockstep, derived from distributed_context() with a null check.
    bool spans_hosts() const;
    // The context of the active hosts that share this mesh, or nullptr if single-host/inactive.
    virtual const multihost::DistributedContext* distributed_context() const { return nullptr; }
    // Whether the work that `event`, recorded on this queue, follows has finished on this host's devices. Does not
    // wait. On fast dispatch, polls each local device's completion counter directly so completion checks remain valid
    // across MeshDevice::reshape() and multi-host meshes; slow dispatch answers from the work it has waited for.
    virtual bool event_completed(const MeshEvent& event);
};

}  // namespace tt::tt_metal::distributed
