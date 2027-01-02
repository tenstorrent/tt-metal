// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>

#include "mesh_command_queue_base.hpp"

namespace tt::tt_metal::experimental {
class KernelConfigBufferImpl;
}  // namespace tt::tt_metal::experimental

namespace tt::tt_metal::distributed {

struct PerDeviceRuntimeArgs;

class SDMeshCommandQueue final : public MeshCommandQueueBase {
private:
    // Distributed context used to synchronize operations done by all active ranks on the given mesh device.
    std::shared_ptr<distributed::multihost::DistributedContext> active_distributed_context_;

protected:
    bool write_shard_to_device(
        const MeshBuffer& buffer,
        const MeshCoordinate& device_coord,
        const void* src,
        const std::optional<BufferRegion>& region,
        ttsl::Span<const SubDeviceId> sub_device_ids = {},
        std::shared_ptr<experimental::PinnedMemory> pinned_memory = nullptr,
        const tt::tt_metal::CoreRangeSet* logical_core_filter = nullptr,
        uint64_t host_page_stride = 0) override;
    void read_shard_from_device(
        const MeshBuffer& buffer,
        const MeshCoordinate& device_coord,
        void* dst,
        std::shared_ptr<experimental::PinnedMemory> pinned_memory,
        const std::optional<BufferRegion>& region,
        std::unordered_map<IDevice*, uint32_t>& num_txns_per_device,
        ttsl::Span<const SubDeviceId> sub_device_ids = {}) override;
    void prepare_shard_reads() override;
    void submit_memcpy_request(
        std::unordered_map<IDevice*, uint32_t>& num_txns_per_device,
        bool blocking,
        std::vector<MemoryPin> memory_pins = {}) override;
    void finish_nolock(ttsl::Span<const SubDeviceId> sub_device_ids = {}) override;
    MeshEvent enqueue_record_event_to_host_nolock(
        ttsl::Span<const SubDeviceId> sub_device_ids = {},
        const std::optional<MeshCoordinateRange>& device_range = std::nullopt) override;
    const distributed::multihost::DistributedContext* distributed_context() const override;
    bool event_completed(const MeshEvent& event) override;

public:
    void wait_for_held_workloads_nolock() override;
    SDMeshCommandQueue(
        MeshDevice* mesh_device,
        uint32_t id,
        std::shared_ptr<ThreadPool> dispatch_thread_pool,
        std::function<std::lock_guard<std::mutex>()> lock_api_function,
        std::shared_ptr<distributed::multihost::DistributedContext> distributed_context);
    ~SDMeshCommandQueue() override;

    bool should_pin_write(const MeshBuffer& buffer, size_t local_bytes, size_t max_shard_bytes) const override;

    std::optional<MeshTraceId> trace_id() const override;

    WorkerConfigBufferMgr& get_config_buffer_mgr(uint32_t index) override;
    void enqueue_mesh_workload(MeshWorkload& mesh_workload, bool blocking) override;
    void enqueue_mesh_workload(
        MeshWorkload& mesh_workload, const experimental::KernelConfigBufferImpl& kernel_config_buffer, bool blocking);

    MeshEvent enqueue_record_event(
        ttsl::Span<const SubDeviceId> sub_device_ids = {},
        const std::optional<MeshCoordinateRange>& device_range = std::nullopt) override;
    MeshEvent enqueue_record_event_to_host(
        ttsl::Span<const SubDeviceId> sub_device_ids = {},
        const std::optional<MeshCoordinateRange>& device_range = std::nullopt) override;
    void enqueue_wait_for_event(const MeshEvent& sync_event) override;
    void enqueue_write_dram_core_counter(
        ttsl::Span<const DeviceMemoryAddress> targets,
        uint32_t value,
        bool blocking,
        ttsl::Span<const SubDeviceId> sub_device_ids = {}) override;
    void finish(ttsl::Span<const SubDeviceId> sub_device_ids = {}) override;
    void reset_worker_state(
        bool reset_launch_msg_state,
        uint32_t num_sub_devices,
        const std::vector<std::pair<CoreRangeSet, uint32_t>>& core_go_message_mapping,
        ttsl::Span<const uint32_t> workers_per_sub_device) override;
    void record_begin(const MeshTraceId& trace_id, const std::shared_ptr<MeshTraceDescriptor>& ctx) override;
    void record_end() override;
    void enqueue_trace(const MeshTraceId& trace_id, bool blocking) override;

    void enable_asynchronous_slow_dispatch();

    // Configure-without-launch mode: enqueue_program writes binaries, CB configs, runtime args and
    // the launch message to L1 but never sends the go signal, so an image can be captured without
    // running it.
    void set_configure_only(bool enable) { configure_only_ = enable; }
    bool is_configure_only() const { return configure_only_; }
    void disable_asynchronous_slow_dispatch();
    bool is_asynchronous_slow_dispatch_enabled() const { return asynchronous_slow_dispatch_enabled_; }

private:
    void wait_for_cores_idle();
    // What finish() waits for, before its cross-host barrier. Called with lock_api_function_() held.
    void wait_idle_nolock();
    void enqueue_mesh_workload_impl(
        MeshWorkload& mesh_workload, bool blocking, const experimental::KernelConfigBufferImpl* kernel_config_buffer);

    // Logical cores of one program, indexed by programmable core type.
    using ProgramCores = std::vector<std::vector<CoreCoord>>;
    // Programs launched on each device and not waited for yet. They share no cores, since a launch first waits for the
    // ones it overlaps. Without asynchronous slow dispatch there is at most one.
    std::unordered_map<ChipId, std::vector<ProgramCores>> programs_in_flight_;

    bool asynchronous_slow_dispatch_enabled_ = false;
    bool configure_only_ = false;
    // Stamped into each recorded event, so a wait can tell whether this queue has moved past it
    std::atomic<uint32_t> num_workloads_enqueued_{0};
    // How many of the enqueued workloads wait_for_cores_idle has seen finish
    std::atomic<uint32_t> num_workloads_idle_{0};

    std::shared_ptr<ThreadPool> launch_thread_pool_;
    void dispatch_program(
        const MeshCoordinateRange& coord_range,
        Program& program,
        bool blocking,
        const PerDeviceRuntimeArgs* per_device_runtime_args = nullptr,
        const experimental::KernelConfigBufferImpl* kernel_config_buffer = nullptr);
    std::mutex logical_cores_mutex_;
};

}  // namespace tt::tt_metal::distributed
