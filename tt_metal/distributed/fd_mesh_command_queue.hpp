// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "mesh_command_queue_base.hpp"

#include <functional>
#include <unordered_map>

#include "tt_metal/common/multi_producer_single_consumer_queue.hpp"
#include "dispatch/cq_shared_state.hpp"
#include "dispatch/dispatch_settings.hpp"
#include "dispatch/launch_message_ring_buffer_state.hpp"
#include "dispatch/worker_config_buffer.hpp"
#include "mesh_trace.hpp"
#include "tt_metal/impl/buffers/dispatch.hpp"
#include "tt_metal/impl/dispatch/ringbuffer_cache.hpp"
#include "tt_metal/impl/program/dispatch.hpp"

#include "trace/trace_node.hpp"

namespace tt::tt_metal {
class Device;
struct ReadCoreDataDescriptor;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {

class SubDeviceSetupCacheTestAccessor;

struct MeshReadEventDescriptor;
struct MeshBufferReadDescriptor;
struct MeshCoreDataReadDescriptor;
struct PerDeviceRuntimeArgs;
struct ResolvedPerDeviceRuntimeArgsField;

using MeshCompletionReaderVariant =
    std::variant<MeshBufferReadDescriptor, MeshReadEventDescriptor, MeshCoreDataReadDescriptor>;

// Words to write at a byte offset of an interleaved DRAM MeshBuffer on every device in device_range. The offset and
// size must be DRAM-aligned, and the span must not cross a page.
struct MeshBufferPatch {
    MeshCoordinateRange device_range;
    uint32_t offset = 0;
    ttsl::Span<const uint32_t> data;
};

class FDMeshCommandQueue final : public MeshCommandQueueBase {
private:
    friend class SubDeviceSetupCacheTestAccessor;

    void populate_read_descriptor_queue();
    void populate_virtual_program_dispatch_core();
    CoreCoord virtual_program_dispatch_core() const;
    CoreType dispatch_core_type() const;

    void submit_replay_buffer(
        const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& worker_descriptors,
        const std::vector<SubDeviceId>& sub_device_ids,
        const MeshBuffer& buffer);

    void increment_num_entries_in_completion_queue();
    MeshEvent enqueue_record_event_helper(
        ttsl::Span<const SubDeviceId> sub_device_ids,
        bool notify_host,
        const std::optional<MeshCoordinateRange>& device_range = std::nullopt,
        ThreadPool::AfterFanOut after = ThreadPool::AfterFanOut::Spin);
    // enqueue_mesh_workload, with or without the fan-out (TT_METAL_WORKLOAD_FAN_OUT). Called with the API lock held.
    template <bool FanOut>
    void enqueue_mesh_workload(MeshWorkload& mesh_workload, bool blocking);
    void write_program_commands_to_devices(
        const std::vector<Device*>& devices,
        ProgramCommandSequence& program_cmd_seq,
        bool stall_first,
        bool stall_before_program);
    // As above for a program with per-device runtime args: each local device of `device_range` gets the sequence
    // with its own values patched in. With `fan_out`, queues one write per device in program_writes_ instead: each
    // worker builds its device's command, so this thread writes nothing the workers read.
    void write_program_commands_to_devices(
        const MeshCoordinateRange& device_range,
        ProgramCommandSequence& program_cmd_seq,
        bool stall_first,
        bool stall_before_program,
        const PerDeviceRuntimeArgs& per_device_runtime_args,
        const std::vector<ResolvedPerDeviceRuntimeArgsField>& resolved,
        bool fan_out = false);
    void add_program_config_bytes(uint64_t bytes);
    // A workload's device writes, collected to fan out across dispatch_thread_pool_.
    struct ProgramWrite {
        Device* device = nullptr;
        ProgramCommandSequence* program_cmd_seq = nullptr;     // nullptr: a go signal sequence
        tt::tt_metal::detail::ProgramImpl* program = nullptr;  // set: the worker updates program_cmd_seq first
        // Per-device runtime args: the fields, patched in with their values at coord_index.
        const std::vector<ResolvedPerDeviceRuntimeArgsField>* resolved = nullptr;
        uint32_t coord_index = 0;
    };
    std::vector<ProgramWrite> program_writes_;
    std::vector<uint32_t> program_write_device_ids_;
    // For a given MeshWorkload, a subgrid is unused if no programs are run on it. Dispatch sequences
    // must be sent to this subgrid to ensure consistent global state across the Virtual Mesh.
    // This function generates and writes dispatch commands forwarding go signal sequences to
    // these subgrids. With `fan_out`, queues them in program_writes_ instead.
    void write_go_signal_sequences_to_unused_sub_grids(
        const std::unordered_set<uint32_t>& chip_ids_in_workload,
        const SubDeviceId& sub_device_id,
        uint32_t expected_num_workers_completed,
        bool mcast_go_signals,
        uint32_t go_ring_slot,
        const program_dispatch::ProgramDispatchMetadata& dispatch_md,
        bool fan_out = false);
    // Clear the num_workers_completed counter on the dispatcher cores corresponding to this CQ.
    void clear_expected_num_workers_completed();
    // The CQs share the worker launch message state, so no CQ may reset it while any of them records a trace.
    bool any_cq_capturing_trace() const;
    MultiProducerSingleConsumerQueue<ReadBufferDescriptor>& get_read_descriptor_queue(IDevice* device);

    void submit_core_data_memcpy_request(
        const ReadCoreDataDescriptor& read_descriptor,
        const MeshCoordinate& device_coord,
        bool blocking,
        ttsl::Span<const SubDeviceId> sub_device_ids = {});

    // Shared across all MeshCommandQueue instances for a MeshDevice.
    std::shared_ptr<CQSharedState> cq_shared_state_;

    // Value keys avoid retaining manager pointers/IDs after removal. Device-specific command bytes
    // live with this CQ and runtime context. Include device order to handle mesh reshaping.
    struct SubDeviceSetupCommands {
        std::vector<Device*> devices;
        std::vector<uint32_t> workers;
        std::vector<std::pair<CoreRangeSet, uint32_t>> core_mapping;
        bool reset_launch_msg_state;
        std::vector<std::vector<vector_aligned<uint32_t>>> device_batches;
    };
    // Most recently used first. Bound retained per-chip blobs and linear lookup cost.
    static constexpr size_t max_sub_device_setup_cache_entries = 8;
    std::vector<SubDeviceSetupCommands> sub_device_setup_commands_;

    DispatchArray<uint32_t> expected_num_workers_completed_{};
    DispatchArray<tt::tt_metal::WorkerConfigBufferMgr> config_buffer_mgr_;
    // CrossNode programs rewrite a program-owned config Buffer at launch. For each
    // program id, remember the worker-completion count that launch will report when
    // finished so a later enqueue of the same program can wait only for that prior to
    // launch.
    DispatchArray<std::unordered_map<uint64_t, uint32_t>> cross_node_program_completion_counts_;

    struct MeshTraceNode {
        std::vector<std::pair<MeshCoordinateRange, TraceNode>> trace_nodes;
        // Per trace_nodes entry: a capture-time snapshot of the program's per-device runtime args, or null.
        std::vector<std::shared_ptr<const PerDeviceRuntimeArgs>> per_device_runtime_args;
        bool multicast_go_signals{false};
        SubDeviceId sub_device_id;
    };

    // The following data structures are only popiulated when the MeshCQ is being used to trace workloads
    // i.e. between record_begin() and record_end() being called
    std::optional<MeshTraceId> trace_id_;
    std::shared_ptr<MeshTraceDescriptor> trace_ctx_;
    std::vector<MeshTraceNode> trace_nodes_;

    CoreCoord dispatch_core_;
    const CoreType dispatch_core_type_;
    // MeshCommandQueues and the MeshDevice share thread-pools for dispatching to and reading from the Mesh
    std::shared_ptr<ThreadPool>
        reader_thread_pool_;  // Thread pool used to read from the Mesh (used by the Completion Queue Reader thread)

    // Member Vars used to control the execution of the Completion Queue Reader thread

    // TODO: Explore other thread-safe data-structures for these queues.
    // Main thread submits request to the completion queue reader through this queue
    MultiProducerSingleConsumerQueue<std::shared_ptr<MeshCompletionReaderVariant>> completion_queue_reads_;
    // Main thread pushes to a queue per physical device, specifying the buffer read configuration that
    // must be used by the completion queue reader. Only used for reading buffer data from the Mesh.
    std::unordered_map<uint32_t, std::unique_ptr<MultiProducerSingleConsumerQueue<ReadBufferDescriptor>>>
        read_descriptors_;
    // CV used by main thread to notify completion queue reader of work
    std::condition_variable reader_thread_cv_;
    std::mutex reader_thread_cv_mutex_;
    // CV used by the completion queue reader to notify the main thread that all work is completed
    std::condition_variable reads_processed_cv_;
    std::mutex reads_processed_cv_mutex_;
    // Number of outstanding reads to be completed by the completion queue reader
    std::atomic<uint32_t> num_outstanding_reads_ = 0;
    // Exit signal for the completion queue reader
    std::atomic<bool> exit_condition_ = false;
    // Pending read MemoryPins stashed while stopping the completion queue reader for quiesce so
    // they are not dropped (triggering PinnedMemoryCache::release / EventSynchronize) before
    // hardware quiesce finishes.
    std::vector<MemoryPin> quiesce_deferred_memory_pins_;
    // Completion Queue Reader thread
    std::thread completion_queue_reader_thread_;
    // Global Mutex (used by both CQs) to safely use the reader_thread_pool_
    inline static std::mutex reader_thread_pool_mutex_;
    // Used to Maintain state: Mark/Check if this data structure is being used for dispatch.
    // This is temporary - will not be needed when we MeshCommandQueue is the only dispatch interface.
    std::atomic<bool> in_use_ = false;
    // Last event ID this CQ handed out, shared by all devices in the mesh.
    std::atomic<uint32_t> last_event_id_ = 0;

    const uint32_t prefetcher_dram_aligned_block_size_;
    const uint64_t prefetcher_cache_sizeB_;
    const uint32_t prefetcher_dram_aligned_num_blocks_;
    const uint32_t prefetcher_cache_manager_size_;
    // The prefetcher cache manager is used to track the state of the prefetcher cache.
    std::unique_ptr<RingbufferCacheManager> prefetcher_cache_manager_;
    // The backup prefetcher cache manager is used to stash away the prefetcher cache state during trace recording.
    std::unique_ptr<RingbufferCacheManager> dummy_prefetcher_cache_manager_;

    // Used to define when the exception should be handled.
    // The goal is to not throw exceptions in loop and do it just once
    // Once this is set to true, whoever gets to the point to handle the exception,
    // it will and set this back to false, so no other thread tries to handle it themselves
    std::atomic<bool> should_handle_exception_{false};

    // Used to store the exception pointer.
    // Since the exception is captured inside a different thread that the main one,
    // we need to store it and let the main thread handle it
    // So python can catch it
    std::exception_ptr thread_exception_ptr_;
    // Exceptions are not compatible with std::atomic, so we need a muted to store it.
    // Since a reader thread will be setting this while the main thread will be handling it,
    // it must be thread safe
    std::mutex exception_mutex_;

    // We are in an unrecoverable state, we need to close as many processes as possible.
    // When this is true, we are generally breaking locks and doing a bit of cleaning
    // so the main thread can handle the exception
    std::atomic<bool> thread_exception_state_ = false;

    // Poll completion-queue reads, aborting early if watcher trips in test mode.
    void wait_for_outstanding_reads(std::unique_lock<std::mutex>& reads_processed_lock);

    // Route watcher faults through the same exception path as the completion-queue reader thread.
    bool record_watcher_error_in_test_mode(ChipId device_id);

    // Distributed context used to synchronize operations done by all active ranks on the given mesh device.
    std::shared_ptr<distributed::multihost::DistributedContext> active_distributed_context_;

    // Records a host-notify event; the completion queue reader calls `on_complete` once it has read the event.
    MeshEvent record_event_to_host_nolock(
        ttsl::Span<const SubDeviceId> sub_device_ids,
        const std::optional<MeshCoordinateRange>& device_range,
        std::function<void(std::chrono::steady_clock::time_point)> on_complete,
        ThreadPool::AfterFanOut after = ThreadPool::AfterFanOut::Spin);

    // Whether the open transfer records start and end events. Set and read under lock_api_function_().
    bool transfer_stats_events_ = false;
    // When the open transfer's start event completed. Set and read only by the completion queue reader.
    std::chrono::steady_clock::time_point transfer_stats_start_;

protected:
    void begin_transfer_stats(
        HostTransferCategory category,
        const std::optional<MeshCoordinateRange>& device_range,
        ttsl::Span<const SubDeviceId> sub_device_ids) override;
    void end_transfer_stats(
        HostTransferCategory category,
        uint64_t bytes,
        const std::optional<MeshCoordinateRange>& device_range,
        ttsl::Span<const SubDeviceId> sub_device_ids) override;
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
    void submit_memcpy_request(
        std::unordered_map<IDevice*, uint32_t>& num_txns_per_device,
        bool blocking,
        std::vector<MemoryPin> memory_pins = {}) override;
    void finish_nolock(ttsl::Span<const SubDeviceId> sub_device_ids = {}) override;
    MeshEvent enqueue_record_event_to_host_nolock(
        ttsl::Span<const SubDeviceId> sub_device_ids = {},
        const std::optional<MeshCoordinateRange>& device_range = std::nullopt) override;
    void invalidate_prefetcher_cache_after_pinned_write() override;
    void prepare_shard_reads() override;

public:
    FDMeshCommandQueue(
        MeshDevice* mesh_device,
        uint32_t id,
        std::shared_ptr<ThreadPool>& dispatch_thread_pool,
        std::shared_ptr<ThreadPool>& reader_thread_pool,
        std::shared_ptr<CQSharedState>& cq_shared_state,
        std::function<std::lock_guard<std::mutex>()> lock_api_function,
        std::shared_ptr<distributed::multihost::DistributedContext> active_distributed_context);

    ~FDMeshCommandQueue() override;

    std::optional<MeshTraceId> trace_id() const override { return this->trace_id_; }

    WorkerConfigBufferMgr& get_config_buffer_mgr(uint32_t index) override { return config_buffer_mgr_[index]; };
    void enqueue_mesh_workload(MeshWorkload& mesh_workload, bool blocking) override;

    // TODO: This will error out for SD mesh command queues
    // - Need to add equivalent APIs for SD and expose via mesh command queue base or mesh command queue
    void enqueue_write_shard_to_core(
        DeviceMemoryAddress address,
        const void* src,
        uint32_t size_bytes,
        bool blocking,
        ttsl::Span<const SubDeviceId> sub_device_ids = {});
    void enqueue_read_shard_from_core(
        DeviceMemoryAddress address,
        void* dst,
        uint32_t size_bytes,
        bool blocking,
        ttsl::Span<const SubDeviceId> sub_device_ids = {});
    void enqueue_write_dram_core_counter(
        ttsl::Span<const DeviceMemoryAddress> targets,
        uint32_t value,
        bool blocking,
        ttsl::Span<const SubDeviceId> sub_device_ids = {}) override;

    MeshEvent enqueue_record_event(
        ttsl::Span<const SubDeviceId> sub_device_ids = {},
        const std::optional<MeshCoordinateRange>& device_range = std::nullopt) override;
    MeshEvent enqueue_record_event_to_host(
        ttsl::Span<const SubDeviceId> sub_device_ids = {},
        const std::optional<MeshCoordinateRange>& device_range = std::nullopt) override;
    void enqueue_wait_for_event(const MeshEvent& sync_event) override;
    void drain_events_from_completion_queue();
    void verify_reported_events_after_draining(const MeshEvent& event);
    void finish(ttsl::Span<const SubDeviceId> sub_device_ids = {}) override;
    void reset_worker_state(
        bool reset_launch_msg_state,
        uint32_t num_sub_devices,
        const std::vector<std::pair<CoreRangeSet, uint32_t>>& core_go_message_mapping,
        ttsl::Span<const uint32_t> workers_per_sub_device) override;
    void record_begin(const MeshTraceId& trace_id, const std::shared_ptr<MeshTraceDescriptor>& ctx) override;
    void record_end() override;
    void enqueue_trace(const MeshTraceId& trace_id, bool blocking) override;
    // Enqueue a command list without entering the mesh-trace lifecycle. `before_submit`, if set, runs under the API
    // lock after the list is accepted and before its commands are submitted, so work it queues elsewhere is ordered
    // with these commands against concurrent replays. It must not take the API lock.
    void enqueue_command_list(
        const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& worker_descriptors,
        const std::vector<SubDeviceId>& sub_device_ids,
        const MeshBuffer& buffer,
        SubDeviceManagerId sub_device_manager_id,
        bool blocking,
        const std::function<void()>& before_submit);
    // Overwrite parts of a command-list buffer. Ordered after earlier replays, and later replays read the new bytes.
    void enqueue_command_list_patch(const MeshBuffer& buffer, ttsl::Span<const MeshBufferPatch> patches);
    // Wait until this host's queued device work completes.
    void drain_device_work();
    // Main function (event loop) for the Completion Queue Reader
    void read_completion_queue();
    // Helper function - read events from Completion Queue
    void read_completion_queue_event(MeshReadEventDescriptor& read_event_descriptor);
    // Helper function - read buffer data from Completion Queue
    void copy_buffer_data_to_user_space(MeshBufferReadDescriptor& read_buffer_descriptor);
    // Helper function - read L1 data from Completion Queue
    void read_l1_data_from_completion_queue(MeshCoreDataReadDescriptor& read_l1_data_descriptor);

    // Prefetcher Cache Manager APIs
    std::pair<bool, size_t> query_prefetcher_cache(uint64_t workload_id, uint32_t lengthB);
    void reset_prefetcher_cache_manager();
    int get_prefetcher_cache_sizeB() const;

    void wait_for_completion(bool reset_launch_msg_state) override;
    void finish_and_reset_in_use() override;
    void throw_if_reader_failed() override;
    bool in_use() override { return in_use_.load(); }
    void request_stop_completion_queue_reader_for_quiesce() override;
    std::vector<MemoryPin> finish_stop_completion_queue_reader_for_quiesce() override;
};

}  // namespace tt::tt_metal::distributed
