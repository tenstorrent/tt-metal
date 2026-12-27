// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dummy_mesh_command_queue.hpp"
#include <distributed/mesh_device_impl.hpp>
#include "tt_metal/impl/threading/thread_pool.hpp"
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

namespace tt::tt_metal::distributed {

DummyMeshCommandQueue::DummyMeshCommandQueue(
    MeshDevice* mesh_device, uint32_t id, std::function<std::lock_guard<std::mutex>()> lock_api_function) :
    MeshCommandQueueBase(
        mesh_device,
        id,
        create_passthrough_thread_pool(mesh_device->impl().get_context_id()),
        std::move(lock_api_function)) {}

std::optional<MeshTraceId> DummyMeshCommandQueue::trace_id() const { return std::nullopt; }

WorkerConfigBufferMgr& DummyMeshCommandQueue::get_config_buffer_mgr(uint32_t /*index*/) {
    TT_THROW("get_config_buffer_mgr() not supported for DummyMeshCommandQueue (inactive rank)");
}

bool DummyMeshCommandQueue::write_shard_to_device(
    const MeshBuffer& /*buffer*/,
    const MeshCoordinate& /*device_coord*/,
    const void* /*src*/,
    const std::optional<BufferRegion>& /*region*/,
    ttsl::Span<const SubDeviceId> /*sub_device_ids*/,
    std::shared_ptr<experimental::PinnedMemory> /*pinned_memory*/,
    const tt::tt_metal::CoreRangeSet* /*logical_core_filter*/,
    uint64_t /*host_page_stride*/) {
    // No-op for inactive rank; no pinned memory used
    return false;
}

void DummyMeshCommandQueue::read_shard_from_device(
    const MeshBuffer& /*buffer*/,
    const MeshCoordinate& /*device_coord*/,
    void* /*dst*/,
    std::shared_ptr<experimental::PinnedMemory> /*pinned_memory*/,
    const std::optional<BufferRegion>& /*region*/,
    std::unordered_map<IDevice*, uint32_t>& /*num_txns_per_device*/,
    ttsl::Span<const SubDeviceId> /*sub_device_ids*/) {
    // No-op for inactive rank
}

void DummyMeshCommandQueue::submit_memcpy_request(
    std::unordered_map<IDevice*, uint32_t>& /*num_txns_per_device*/,
    bool /*blocking*/,
    std::vector<MemoryPin> /*memory_pins*/) {
    // No-op for inactive rank
}

void DummyMeshCommandQueue::finish_nolock(ttsl::Span<const SubDeviceId> /*sub_device_ids*/) {
    // No-op for inactive rank
}

MeshEvent DummyMeshCommandQueue::enqueue_record_event_to_host_nolock(
    ttsl::Span<const SubDeviceId> /*sub_device_ids*/, const std::optional<MeshCoordinateRange>& device_range) {
    // Return dummy event for inactive rank
    return MeshEvent(0, *this, device_range.value_or(MeshCoordinateRange(mesh_device_->shape())));
}

void DummyMeshCommandQueue::enqueue_mesh_workload(MeshWorkload& /*mesh_workload*/, bool /*blocking*/) {
    // Nothing runs on an inactive rank, so no workload held for this queue still runs.
    ReleasedWorkloads released;
    auto lock = lock_api_function_();
    this->take_held_workloads_nolock(released);
}

MeshEvent DummyMeshCommandQueue::enqueue_record_event(
    ttsl::Span<const SubDeviceId> /*sub_device_ids*/, const std::optional<MeshCoordinateRange>& device_range) {
    // Return dummy event for inactive rank
    return MeshEvent(0, *this, device_range.value_or(MeshCoordinateRange(mesh_device_->shape())));
}

MeshEvent DummyMeshCommandQueue::enqueue_record_event_to_host(
    ttsl::Span<const SubDeviceId> sub_device_ids, const std::optional<MeshCoordinateRange>& device_range) {
    // Call the no-lock version since we don't need synchronization for inactive rank
    return this->enqueue_record_event_to_host_nolock(sub_device_ids, device_range);
}

void DummyMeshCommandQueue::enqueue_wait_for_event(const MeshEvent& /*sync_event*/) {
    // No-op for inactive rank
}

void DummyMeshCommandQueue::enqueue_write_dram_core_counter(
    ttsl::Span<const DeviceMemoryAddress> /*targets*/,
    uint32_t /*value*/,
    bool /*blocking*/,
    ttsl::Span<const SubDeviceId> /*sub_device_ids*/) {
    // No-op for inactive rank: no local device to signal.
}

void DummyMeshCommandQueue::finish(ttsl::Span<const SubDeviceId> /*sub_device_ids*/) {
    // Nothing to wait for on an inactive rank, but the workloads held for this queue have finished.
    ReleasedWorkloads released;
    auto lock = lock_api_function_();
    this->take_held_workloads_nolock(released);
}

void DummyMeshCommandQueue::reset_worker_state(
    bool /*reset_launch_msg_state*/,
    uint32_t /*num_sub_devices*/,
    const std::vector<std::pair<CoreRangeSet, uint32_t>>& /*core_go_message_mapping*/,
    ttsl::Span<const uint32_t> /*workers_per_sub_device*/) {
    // No-op for inactive rank
}

void DummyMeshCommandQueue::record_begin(
    const MeshTraceId& /*trace_id*/, const std::shared_ptr<MeshTraceDescriptor>& /*ctx*/) {
    TT_THROW("Trace operations not supported for DummyMeshCommandQueue (inactive rank)");
}

void DummyMeshCommandQueue::record_end() {
    TT_THROW("Trace operations not supported for DummyMeshCommandQueue (inactive rank)");
}

void DummyMeshCommandQueue::enqueue_trace(const MeshTraceId& /*trace_id*/, bool /*blocking*/) {
    TT_THROW("Trace operations not supported for DummyMeshCommandQueue (inactive rank)");
}

void DummyMeshCommandQueue::release_completed_workloads() {
    // Nothing runs on an inactive rank, so every workload held for this queue is already complete.
    ReleasedWorkloads released;
    auto lock = lock_api_function_();
    this->take_held_workloads_nolock(released);
}

}  // namespace tt::tt_metal::distributed
