// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/buffers/buffer_impl.hpp"
#include <tt_stl/fmt.hpp>
#include "fd_mesh_command_queue.hpp"

#include <tracy/Tracy.hpp>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include "mesh_event_impl.hpp"
#include <tt-metalium/mesh/allocator.hpp>
#include <algorithm>
#include <array>
#include <functional>
#include <mutex>
#include <optional>
#include <type_traits>
#include <utility>

#include <tt_stl/assert.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "impl/device/device_impl.hpp"
#include "llrt.hpp"
#include "impl/context/metal_context.hpp"
#include "dispatch/dispatch_settings.hpp"
#include "dispatch/data_collection.hpp"
#include "dispatch/device_command.hpp"
#include "dispatch/device_command_calculator.hpp"
#include "event/dispatch.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include "mesh_coord_utils.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include "mesh_workload_impl.hpp"
#include "sub_device/sub_device_manager_tracker.hpp"
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/strong_type.hpp>
#include "dispatch/host_cq.hpp"
#include "trace/trace_buffer.hpp"
#include "trace/trace_capture_buffer.hpp"
#include "tt_metal/impl/threading/thread_pool.hpp"
#include "tt_metal/common/multi_producer_single_consumer_queue.hpp"
#include "tt_metal/distributed/mesh_workload_utils.hpp"
#include "tt_metal/impl/buffers/dispatch.hpp"
#include "tt_metal/impl/program/dispatch.hpp"
#include "tt_metal/impl/trace/dispatch.hpp"
#include "tt_metal/impl/program/program_command_sequence.hpp"
#include "tt_metal/impl/allocator/allocator.hpp"
#include "impl/profiler/host_capture.hpp"
#include "tt_metal/tools/profiler/tt_metal_tracy.hpp"
#include "tt_metal/impl/device/dispatch.hpp"
#include "llrt/tt_cluster.hpp"
#include <tt-metalium/observability/capture_hooks.hpp>
#include <internal/mesh_device.hpp>
#include <impl/dispatch/dispatch_mem_map.hpp>
#include <distributed/mesh_device_impl.hpp>
#include "dispatch/simple_trace_allocator.hpp"
#if defined(TT_UMD_BUILD_SIMULATION)
#include "buffers/simulator_direct_write.hpp"
#endif

namespace tt::tt_metal {
struct ProgramCommandSequence;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {

namespace {

// Don't use std::forward since we are in a loop.
// NOLINTBEGIN(cppcoreguidelines-missing-std-forward)
template <typename Container, typename Func>
void for_each_local(MeshDevice* mesh_device, const Container& container, Func&& func) {
    std::for_each(std::cbegin(container), std::cend(container), [&](const auto& coord) {
        if (mesh_device->impl().is_local(coord)) {
            std::invoke(func, coord);
        }
    });
}
// NOLINTEND(cppcoreguidelines-missing-std-forward)

// The config-buffer manager is mesh-global. Covered devices receive this stall through their program sequence;
// unused devices must receive it with their go signal before a later workload can overwrite the globally freed ring
// region.
std::optional<uint32_t> config_ring_sync_count(const program_dispatch::ProgramDispatchMetadata& dispatch_md) {
    if (dispatch_md.stall_first || dispatch_md.stall_before_program) {
        return dispatch_md.sync_count;
    }
    return std::nullopt;
}

// Calls fn(device) for each device; with `fan_out`, in one parallel_for on `pool`.
template <typename Fn>
void for_each_device(ThreadPool& pool, bool fan_out, const std::vector<Device*>& devices, const Fn& fn) {
    if (!fan_out || devices.size() < 2) {
        for (auto* device : devices) {
            fn(*device);
        }
        return;
    }
    static thread_local std::vector<uint32_t> device_ids;
    device_ids.clear();
    for (const auto* device : devices) {
        device_ids.push_back(device->id());
    }
    pool.parallel_for(device_ids, [&](size_t i) { fn(*devices[i]); });
}

// Only a profiler reads the recorded sub-device mapping back, and the values that decide whether to
// record are constant across every program in a launch. Resolve them once, then record per program.
class SubDeviceRecorder {
public:
    SubDeviceRecorder(MeshDevice* mesh_device, SubDeviceId sub_device_id) :
        context_id_(mesh_device->impl().get_context_id()),
        manager_id_(*mesh_device->get_active_sub_device_manager_id()) {
        // Skip programs that didn't opt into a user-defined sub-device manager.
        enabled_ = manager_id_ != *mesh_device->get_default_sub_device_manager_id() &&
                   tt::IsProgramMetadataRecordingEnabled(context_id_);
        if (enabled_) {
            num_available_worker_cores_ = mesh_device->num_worker_cores(HalProgrammableCoreType::TENSIX, sub_device_id);
        }
    }

    bool enabled() const { return enabled_; }

    void record(ChipId device_id, uint64_t runtime_id, SubDeviceId sub_device_id) const {
        tt::RecordProgramSubDevice(
            context_id_, device_id, manager_id_, runtime_id, sub_device_id, num_available_worker_cores_);
    }

    void record(const std::vector<Device*>& devices, uint64_t runtime_id, SubDeviceId sub_device_id) const {
        if (!enabled_) {
            return;
        }
        for (const auto* device : devices) {
            record(device->id(), runtime_id, sub_device_id);
        }
    }

private:
    ContextId context_id_;
    uint64_t manager_id_ = 0;
    uint32_t num_available_worker_cores_ = 0;
    bool enabled_ = false;
};

[[maybe_unused]] MeshCoordinate get_local_start_coord(MeshDevice* mesh_device, const MeshCoordinateRange& range) {
    for (const auto& coord : range) {
        if (mesh_device->impl().is_local(coord)) {
            return coord;
        }
    }
    TT_THROW("No local device found for range");
}

dispatch_telemetry_types::SMCDispatchCoreCoords build_smc_dispatch_core_coords(Device& device, uint8_t cq_id) {
    auto& context = MetalContext::instance(device.get_context_id());

    auto pack_logical_dispatch_core = [&](const tt_cxy_pair& logical_cxy) {
        const CoreType core_type = context.get_dispatch_core_manager().get_dispatch_core_type();
        const CoreCoord virtual_core =
            device.virtual_core_from_logical_core(CoreCoord{logical_cxy.x, logical_cxy.y}, core_type);
        return dispatch_telemetry_types::pack_smc_dispatch_core_xy(
            static_cast<uint16_t>(virtual_core.x), static_cast<uint16_t>(virtual_core.y));
    };

    auto& dcm = context.get_dispatch_core_manager();
    const uint16_t channel = context.get_cluster().get_assigned_channel_for_device(device.id());
    const ChipId chip = device.id();

    // dcm getters are not read only, they allocate new cores as a side effect. Verify that a core
    // is allocated before retrieving its coordinates.
    dispatch_telemetry_types::SMCDispatchCoreCoords coords;
    if (dcm.is_prefetcher_core_allocated(chip, channel, cq_id)) {
        coords.prefetch_xy = pack_logical_dispatch_core(dcm.prefetcher_core(chip, channel, cq_id));
    } else if (dcm.is_prefetcher_d_core_allocated(chip, channel, cq_id)) {
        coords.prefetch_xy = pack_logical_dispatch_core(dcm.prefetcher_d_core(chip, channel, cq_id));
    }
    if (dcm.is_dispatcher_core_allocated(chip, channel, cq_id)) {
        coords.dispatch_xy = pack_logical_dispatch_core(dcm.dispatcher_core(chip, channel, cq_id));
    } else if (dcm.is_dispatcher_d_core_allocated(chip, channel, cq_id)) {
        coords.dispatch_xy = pack_logical_dispatch_core(dcm.dispatcher_d_core(chip, channel, cq_id));
    }
    coords.dispatch_s_xy = dcm.is_dispatcher_s_core_allocated(chip, channel, cq_id)
                               ? pack_logical_dispatch_core(dcm.dispatcher_s_core(chip, channel, cq_id))
                               : dispatch_telemetry_types::INVALID_SMC_DISPATCH_CORE_COORDS;
    return coords;
}

}  // namespace

struct MeshReadEventDescriptor {
    ReadEventDescriptor single_device_descriptor;
    // Physical local devices snapshotted under api_mutex_ so the completion reader does not
    // touch MeshDeviceImpl::view_ concurrently with MeshDevice::reshape().
    std::vector<Device*> devices;
    // Called by the completion queue reader, with the time it read the event from every device in the range. Not
    // called once the reader is exiting.
    std::function<void(std::chrono::steady_clock::time_point)> on_complete;
};

struct MeshBufferReadDescriptor {
    std::unordered_map<IDevice*, uint32_t> num_reads_per_dev;
    // Keeps host-buffer memory alive until the reader thread finishes the async memcpy.
    // Without this, a caller that discards the returned Tensor before synchronize_device()
    // would free the destination buffer while the NumaAwareExecutor thread is still copying
    // into it (use-after-free / SIGSEGV in libumd read_from_sysmem). See issue #43638.
    std::vector<MemoryPin> memory_pins;
};

struct MeshCoreDataReadDescriptor {
    ReadCoreDataDescriptor single_core_descriptor;
    // Physical local device snapshotted under api_mutex_ so the completion reader does not
    // touch MeshDeviceImpl::view_ concurrently with MeshDevice::reshape().
    Device* device = nullptr;
};

FDMeshCommandQueue::FDMeshCommandQueue(
    MeshDevice* mesh_device,
    uint32_t id,
    std::shared_ptr<ThreadPool>& dispatch_thread_pool,
    std::shared_ptr<ThreadPool>& reader_thread_pool,
    std::shared_ptr<CQSharedState>& cq_shared_state,
    std::function<std::lock_guard<std::mutex>()> lock_api_function,
    std::shared_ptr<distributed::multihost::DistributedContext> distributed_context) :
    MeshCommandQueueBase(mesh_device, id, dispatch_thread_pool, std::move(lock_api_function)),
    cq_shared_state_(cq_shared_state),
    dispatch_core_type_(mesh_device->impl().metal_context().get_dispatch_core_manager().get_dispatch_core_type()),
    reader_thread_pool_(reader_thread_pool),
    prefetcher_dram_aligned_block_size_(mesh_device->impl().metal_env().get_hal().get_alignment(HalMemType::DRAM)),
    prefetcher_cache_sizeB_(mesh_device->impl().metal_context().dispatch_mem_map().ringbuffer_size()),
    prefetcher_dram_aligned_num_blocks_(prefetcher_cache_sizeB_ / prefetcher_dram_aligned_block_size_),
    prefetcher_cache_manager_size_(
        1 << (std::bit_width(std::min(1024u, std::max(2u, prefetcher_dram_aligned_num_blocks_ >> 4))) - 1)),
    prefetcher_cache_manager_(std::make_unique<RingbufferCacheManager>(
        prefetcher_dram_aligned_block_size_, prefetcher_dram_aligned_num_blocks_, prefetcher_cache_manager_size_)),
    dummy_prefetcher_cache_manager_(std::make_unique<RingbufferCacheManager>(
        prefetcher_dram_aligned_block_size_, prefetcher_dram_aligned_num_blocks_, prefetcher_cache_manager_size_)),
    active_distributed_context_(std::move(distributed_context)) {
    program_dispatch::reset_config_buf_mgrs_and_expected_workers(
        mesh_device_->impl().metal_env().get_hal(),
        config_buffer_mgr_,
        expected_num_workers_completed_,
        DispatchSettings::DISPATCH_MESSAGE_ENTRIES,
        mesh_device_->allocator_impl()->get_config().l1_unreserved_base);
    this->populate_virtual_program_dispatch_core();

    for (auto* device : mesh_device_->impl().get_devices()) {
        if (auto* physical_device = dynamic_cast<Device*>(device)) {
            physical_device->update_smc_dispatch_telemetry_for_fast_dispatch(
                this->id_, build_smc_dispatch_core_coords(*physical_device, this->id_));
        }
    }

    this->populate_read_descriptor_queue();
    completion_queue_reader_thread_ = std::thread(&FDMeshCommandQueue::read_completion_queue, this);
}

FDMeshCommandQueue::~FDMeshCommandQueue() {
    if (trace_id_.has_value()) {
        // Destroyed mid-capture: the trace is dropped, so this CQ no longer blocks the others.
        cq_shared_state_->num_cqs_capturing_trace.fetch_sub(1, std::memory_order_relaxed);
    }
    // Devices without dispatch firmware (mock, emulated slow dispatch) have no completion queues, skip validation
    const bool no_dispatch_firmware = !this->runs_dispatch_firmware();

    // After a device error the dispatcher waits forever on the failed worker, so this would never complete.
    if (in_use_ && !thread_exception_state_.load(std::memory_order_acquire) &&
        !mesh_device_->impl().metal_context().device_error_detected()) {
        // If the FDMeshCommandQueue is being used, have it clear worker state
        // before going out of scope. This is a blocking operation - it waits
        // for all queued up work to complete.
        // This allows physical device close to proceed correctly, since we still
        // rely on single device CQs during this step. Not needed for functionality
        // once single device CQs are removed, however this is still good practice.
        this->clear_expected_num_workers_completed();
    }

    // Log warnings instead of aborting - destructors should never throw or abort.
    // Only observe reader-owned state here: the completion reader thread may still
    // pop completion_queue_reads_ and update num_outstanding_reads_ until join().
    if (!no_dispatch_firmware) {
        if (!completion_queue_reads_.empty()) {
            log_warning(
                LogMetal,
                "FDMeshCommandQueue destructor: completion reader queue is not empty. "
                "This may indicate a device hang or timeout occurred.");
        }

        for (const auto& queue : read_descriptors_) {
            if (!queue.second->empty()) {
                log_warning(
                    LogMetal,
                    "FDMeshCommandQueue destructor: buffer read requests still outstanding for device {}. "
                    "This may indicate a device hang or timeout occurred.",
                    queue.first);
            }
        }

        if (auto reads = num_outstanding_reads_.load(); reads != 0) {
            log_warning(
                LogMetal,
                "FDMeshCommandQueue destructor: {} outstanding reads remaining. "
                "This may indicate a device hang or timeout occurred.",
                reads);
        }
    }

    // Signal reader thread to exit and wait for it to finish
    {
        std::lock_guard lock(reader_thread_cv_mutex_);
        exit_condition_ = true;
        reader_thread_cv_.notify_one();
    }
    completion_queue_reader_thread_.join();

    // After join(), this destructor has exclusive ownership of reader state and
    // can safely perform destructive cleanup.
    completion_queue_reads_.clear();
    num_outstanding_reads_.store(0);
}

void FDMeshCommandQueue::populate_read_descriptor_queue() {
    for (auto device_id : mesh_device_->get_device_ids()) {
        read_descriptors_.emplace(
            device_id, std::make_unique<MultiProducerSingleConsumerQueue<ReadBufferDescriptor>>());
    }
}

void FDMeshCommandQueue::populate_virtual_program_dispatch_core() {
    if (!this->runs_dispatch_firmware()) {
        this->dispatch_core_ = CoreCoord{0, 0};
        return;
    }

    int device_idx = 0;
    for (auto* device : mesh_device_->impl().get_devices()) {
        if (device_idx) {
            TT_FATAL(
                this->dispatch_core_ == device->virtual_program_dispatch_core(this->id_),
                "Expected Dispatch Cores to match across devices in a Mesh");
        } else {
            this->dispatch_core_ = device->virtual_program_dispatch_core(this->id_);
        }
        device_idx++;
    }
}

CoreCoord FDMeshCommandQueue::virtual_program_dispatch_core() const { return this->dispatch_core_; }

CoreType FDMeshCommandQueue::dispatch_core_type() const { return this->dispatch_core_type_; }

bool FDMeshCommandQueue::record_watcher_error_in_test_mode(ChipId device_id) {
    auto& context = mesh_device_->impl().metal_context();
    const auto error_message = tt::llrt::internal_::get_watcher_error_message_in_test_mode(context, device_id);
    if (!error_message.has_value()) {
        return false;
    }

    try {
        TT_THROW("{}", *error_message);
    } catch (...) {
        {
            std::lock_guard<std::mutex> exception_lock(exception_mutex_);
            thread_exception_ptr_ = std::current_exception();
            should_handle_exception_.store(true);
        }

        thread_exception_state_.store(true);
        exit_condition_.store(true);
        reads_processed_cv_.notify_all();
        reader_thread_cv_.notify_all();
        return true;
    }
}

void FDMeshCommandQueue::wait_for_outstanding_reads(std::unique_lock<std::mutex>& reads_processed_lock) {
    const auto predicate = [this] { return num_outstanding_reads_.load() == 0 || thread_exception_state_.load(); };

    const auto& rtoptions = mesh_device_->impl().metal_env().get_rtoptions();
    if (rtoptions.get_watcher_enabled() && rtoptions.get_test_mode_enabled()) {
        const auto device_id = mesh_device_->get_device_ids().at(0);
        constexpr auto poll_interval = std::chrono::milliseconds(100);
        while (num_outstanding_reads_.load() != 0 && !thread_exception_state_.load()) {
            if (record_watcher_error_in_test_mode(device_id)) {
                return;
            }
            reads_processed_cv_.wait_for(reads_processed_lock, poll_interval, predicate);
        }
    } else {
        reads_processed_cv_.wait(reads_processed_lock, predicate);
    }
}

void FDMeshCommandQueue::clear_expected_num_workers_completed() {
    if (!this->runs_dispatch_firmware()) {
        return;
    }

    auto sub_device_ids = buffer_dispatch::select_sub_device_ids(mesh_device_, {});
    auto event = MeshEvent(++last_event_id_, *this, MeshCoordinateRange(mesh_device_->shape()));

    // Issue commands to clear expected_num_workers_completed counter(s) on the dispatcher
    for (auto* device : mesh_device_->impl().get_devices()) {
        event_dispatch::issue_record_event_commands(
            mesh_device_,
            device->id(),
            event.impl().id(),
            host_cq(*device, id_),
            mesh_device_->num_hw_cqs(),
            sub_device_ids,
            expected_num_workers_completed_,
            true, /* notify_host */
            true /* clear_count */);
    }
    // Clear counter(s) on host to reflect update device state
    for (auto sub_device_id : sub_device_ids) {
        expected_num_workers_completed_[*sub_device_id] = 0;
        cross_node_program_completion_counts_[*sub_device_id].clear();
    }

    // Block after clearing counter(s) on dispatcher
    completion_queue_reads_.push(std::make_shared<MeshCompletionReaderVariant>(
        std::in_place_type<MeshReadEventDescriptor>,
        ReadEventDescriptor(event.impl().id()),
        mesh_device_->impl().get_devices()));
    this->increment_num_entries_in_completion_queue();
    std::unique_lock<std::mutex> lock(reads_processed_cv_mutex_);
    this->wait_for_outstanding_reads(lock);
}

void FDMeshCommandQueue::enqueue_mesh_workload(MeshWorkload& mesh_workload, bool blocking) {
    ReleasedWorkloads released;
    // Before reading the device list: reshape() replaces it under this lock.
    auto lock = lock_api_function_();
    // Two copies, so the default one is compiled without the fan-out path.
    if (mesh_device_->impl().metal_env().get_rtoptions().get_workload_fan_out() &&
        mesh_device_->impl().get_devices().size() > 1) {
        this->enqueue_mesh_workload<true>(mesh_workload, blocking, released);
    } else {
        this->enqueue_mesh_workload<false>(mesh_workload, blocking, released);
    }
}

// With `FanOut`, every device write, including the go signals to unused devices, runs in one parallel_for on the
// dispatch pool. Called with the API lock held.
template <bool FanOut>
void FDMeshCommandQueue::enqueue_mesh_workload(
    MeshWorkload& mesh_workload, bool blocking, ReleasedWorkloads& released) {
    ZoneScopedN("EnqueueProgram");
    host_capture::note_fast_dispatch(mesh_device_->impl().metal_env().get_rtoptions());
    in_use_ = true;
    // The active sub-device manager id doubles as the key for per-program cached command sequences.
    const uint64_t active_sub_device_manager_id = *mesh_device_->get_active_sub_device_manager_id();
    const auto& sub_device_ids = mesh_workload.impl().determine_sub_device_ids(mesh_device_);
    TT_FATAL(sub_device_ids.size() == 1, "Programs must be executed on a single sub-device");
    SubDeviceId sub_device_id = *(sub_device_ids.begin());
    auto mesh_device_id = mesh_device_->id();
    const ProgramBinaryStatus program_binary_status = mesh_workload.impl().get_program_binary_status(mesh_device_id);
    if (!trace_id_.has_value()) {
        auto& sub_device_cq_owner = cq_shared_state_->sub_device_cq_owner;
        auto& sub_device = sub_device_cq_owner[*sub_device_id];
        sub_device.take_ownership(sub_device_id, this->id_);
    }

    TT_FATAL(
        program_binary_status != ProgramBinaryStatus::NotSent,
        "Expected program binaries to be written to the MeshDevice.");

    // Compute number of workers being used for this workload.
    uint32_t num_workers = 0;
    bool mcast_go_signals = mesh_workload.impl().runs_on_noc_multicast_only_cores();

    if (mcast_go_signals) {
        num_workers += mesh_device_->num_worker_cores(HalProgrammableCoreType::TENSIX, sub_device_id);
    }

    TracyTTMetalEnqueueMeshWorkloadTrace(mesh_device_, mesh_workload, this->trace_id());

    if (trace_id_.has_value()) {
        TT_FATAL(!blocking, "Blocking is not supported when recording a trace.");
        // Validate per-device runtime args before recording anything (a failure must not leave a partial node).
        if (mesh_workload.impl().has_per_device_runtime_args()) {
            for (auto& [device_range, program] : mesh_workload.get_programs()) {
                (void)mesh_workload.impl().per_device_runtime_args(device_range);
            }
        }
        trace_nodes_.push_back(MeshTraceNode{});
        auto& trace_node = trace_nodes_.back();
        bool use_prefetcher_cache =
            mesh_workload.impl().get_finalized_metadata().max_program_kernels_sizeB <= this->prefetcher_cache_sizeB_;
        for (auto& [device_range, program] : mesh_workload.get_programs()) {
            trace_node.trace_nodes.push_back(std::pair<MeshCoordinateRange, TraceNode>(
                device_range,
                program_dispatch::create_trace_node(program.impl(), mesh_device_, num_workers, use_prefetcher_cache)));
            // Snapshot ephemeral L1 regions and core usage alongside the trace node, before any subsequent
            // program mutation (e.g., UpdateCircularBufferTotalSize) can invalidate them prior to record_end().
            if (::tt::tt_metal::trace_allocation_tracking_enabled()) {
                trace_ctx_->ephemeral_l1_footprints.append(program.impl(), sub_device_id, device_range);
                trace_ctx_->recorded_cores.push_back(
                    ::tt::tt_metal::detail::make_recorded_core_usage(device_range, program.impl()));
            }
            // Snapshot the per-device runtime args with the node, as create_trace_node snapshots the program's own.
            std::shared_ptr<const PerDeviceRuntimeArgs> per_device_snapshot;
            if (const auto* per_device = mesh_workload.impl().per_device_runtime_args(device_range)) {
                per_device_snapshot = snapshot_per_device_runtime_args(*per_device);
            }
            trace_node.per_device_runtime_args.push_back(std::move(per_device_snapshot));
        }
        trace_node.multicast_go_signals = mcast_go_signals;
        trace_node.sub_device_id = sub_device_id;
        return;
    }

    // Per-device runtime args: validate and resolve every program's before any queue state changes or anything is
    // written, so an error leaves the queue as it was.
    struct ResolvedProgramArgs {
        const MeshCoordinateRange* range;
        const PerDeviceRuntimeArgs* per_device;
        const std::vector<ResolvedPerDeviceRuntimeArgsField>* resolved;
    };
    static thread_local std::vector<ResolvedProgramArgs> per_device_runtime_args;
    per_device_runtime_args.clear();
    if (mesh_workload.impl().has_per_device_runtime_args()) {
        for (auto& [device_range, program] : mesh_workload.get_programs()) {
            if (const auto* per_device = mesh_workload.impl().per_device_runtime_args(
                    device_range, /*commit_changed_devices_only=*/FanOut)) {
                per_device_runtime_args.push_back(ResolvedProgramArgs{
                    &device_range,
                    per_device,
                    &resolve_per_device_runtime_args_cached(
                        *per_device,
                        mesh_workload.impl().get_dispatch_cmds_for_program(program, active_sub_device_manager_id))});
            }
        }
    }

    const tt::TargetDevice target = this->get_target_device_type();
    if (target == tt::TargetDevice::Mock) {
        // Mock devices run nothing and do not run the completion-queue reader thread; release without recording events.
        this->take_held_workloads_nolock(released);
    } else if (target != tt::TargetDevice::Emule && program_binary_status == ProgramBinaryStatus::InFlight) {
        // Recorded after validation and before advancing expected_num_workers_completed_: InFlight binaries already
        // sync on all prior workers of this sub-device in reserve_space_in_kernel_config_buffer, so committed workloads
        // do not stall other sub-devices.
        this->record_held_completions_nolock(sub_device_id);
    }

    program_dispatch::ProgramDispatchMetadata dispatch_metadata;
    // Expected number of workers from the previous run
    uint32_t expected_num_workers_completed = trace_id_.has_value()
                                                  ? trace_ctx_->descriptors[sub_device_id].num_completion_worker_cores
                                                  : expected_num_workers_completed_[*sub_device_id];
    const auto updated_worker_counts =
        program_dispatch::get_expected_num_workers_completed_updates(expected_num_workers_completed, num_workers);

    // Need to stall and reset counters if host wraps
    if (updated_worker_counts.wrapped) [[unlikely]] {
        get_config_buffer_mgr(*sub_device_id).mark_completely_full(0);
        cross_node_program_completion_counts_[*sub_device_id].clear();
        for (auto* device : mesh_device_->impl().get_devices()) {
            program_dispatch::reset_expected_num_workers_completed_on_device(
                static_cast<Device*>(device),  // NOLINT(cppcoreguidelines-pro-type-static-cast-downcast)
                sub_device_id,
                expected_num_workers_completed,
                id());
        }
    }

    expected_num_workers_completed_[*sub_device_id] = updated_worker_counts.current;
    expected_num_workers_completed = updated_worker_counts.previous;

    // Only order CrossNode config Buffer rewrites when this workload re-launches a
    // program that previously used CrossNode on this CQ. Non-zero sync_count means "wait until that prior launch."
    uint32_t program_ordering_sync_count = 0;
    const auto& cross_node_program_ids = mesh_workload.impl().get_cross_node_program_ids();
    for (const uint64_t program_id : cross_node_program_ids) {
        const auto it = cross_node_program_completion_counts_[*sub_device_id].find(program_id);
        if (it != cross_node_program_completion_counts_[*sub_device_id].end()) {
            program_ordering_sync_count = std::max(program_ordering_sync_count, it->second);
        }
    }

    const auto& program_config_sizes = mesh_workload.impl().get_program_config_sizes();
    // Reserve space in the L1 Kernel Config Ring Buffer for this workload.
    program_dispatch::reserve_space_in_kernel_config_buffer(
        this->get_config_buffer_mgr(*sub_device_id),
        program_config_sizes,
        program_binary_status,
        num_workers,
        expected_num_workers_completed,
        program_ordering_sync_count,
        dispatch_metadata);

    const bool covers_entire_mesh = mesh_workload.impl().get_num_program_devices() == mesh_device_->shape().mesh_size();
    std::unordered_set<uint32_t> chip_ids_in_workload;
    if (!covers_entire_mesh) {
        chip_ids_in_workload.reserve(mesh_device_->num_devices());
    }

    auto max_program_kernels_sizeB = mesh_workload.impl().get_max_program_kernels_sizeB();
    bool use_prefetcher_cache = mesh_workload.impl().use_prefetcher_cache_;
    if (use_prefetcher_cache) {
        bool is_cached;
        uint32_t cache_offset;
        std::tie(is_cached, cache_offset) =
            this->query_prefetcher_cache(mesh_workload.impl().get_id(), max_program_kernels_sizeB);
        TT_ASSERT(
            cache_offset + max_program_kernels_sizeB <= this->prefetcher_cache_sizeB_,
            "Prefetcher cache offset: {}, max_program_kernels_sizeB: {}, prefetcher_cache_sizeB: {}",
            cache_offset,
            max_program_kernels_sizeB,
            this->prefetcher_cache_sizeB_);
        dispatch_metadata.prefetcher_cache_info.is_cached = is_cached;
        dispatch_metadata.prefetcher_cache_info.offset = cache_offset;
        dispatch_metadata.prefetcher_cache_info.mesh_max_program_kernels_sizeB = max_program_kernels_sizeB;
    } else {
        // prefetcher cache will be overwritten, reset for next workload
        this->reset_prefetcher_cache_manager();
    }

    const uint32_t mcast_launch_msg_wptr =
        cq_shared_state_->worker_launch_message_buffer_state[*sub_device_id].get_mcast_wptr();
    const SubDeviceRecorder sub_device_recorder(mesh_device_, sub_device_id);
#if defined(TRACY_ENABLE)
    // Device zones reach Tracy only while a profiler is connected.
    const bool tag_tracy_zones =
        !tt::tt_metal::getDeviceProfilerState(mesh_device_->impl().metal_env()) && TracyIsConnected;
#endif

    if constexpr (FanOut) {
        program_writes_.clear();
        program_write_device_ids_.clear();
    }

    // Iterate over all programs. Update dispatch commands per program to reflect
    // current device state. Write the finalized program command sequence to each
    // physical device tied to the program.
    for (auto& [device_range, program] : mesh_workload.get_programs()) {
        auto& program_cmd_seq =
            mesh_workload.impl().get_dispatch_cmds_for_program(program, active_sub_device_manager_id);
        TT_ASSERT(
            use_prefetcher_cache == program_cmd_seq.prefetcher_cache_used,
            "use_prefetcher_cache: {}, program_cmd_seq.prefetcher_cache_used: {}",
            use_prefetcher_cache,
            program_cmd_seq.prefetcher_cache_used);
        const auto& local_devices = mesh_device_->impl().get_local_devices(device_range);
        const ResolvedProgramArgs* per_device_resolved = nullptr;
        for (const auto& entry : per_device_runtime_args) {
            if (*entry.range == device_range) {
                per_device_resolved = &entry;
            }
        }
        // With the fan-out, a program on one device without per-device args is updated by that device's worker. With
        // host transfer stats on, it's updated here, so the counted bytes match the written ones.
        bool update_on_worker = false;
        if constexpr (FanOut) {
            update_on_worker =
                local_devices.size() == 1 && per_device_resolved == nullptr && !host_transfer_stats_->enabled();
        }
        if (!update_on_worker) {
            program_dispatch::update_program_dispatch_commands(
                program.impl(),
                program_cmd_seq,
                mcast_launch_msg_wptr,
                expected_num_workers_completed,
                dispatch_metadata,
                program_binary_status);
        } else {
            // Here, not on the workers: it takes a process-wide mutex.
            RecordProgramMetadata(program.impl().get_context_id(), program.impl());
        }

        sub_device_recorder.record(local_devices, program.get_runtime_id(), sub_device_id);
        if (per_device_resolved != nullptr) {
            this->write_program_commands_to_devices(
                device_range,
                program_cmd_seq,
                dispatch_metadata.stall_first,
                dispatch_metadata.stall_before_program,
                *per_device_resolved->per_device,
                *per_device_resolved->resolved,
                FanOut);
        } else if constexpr (FanOut) {
            ProgramWrite write{
                .program_cmd_seq = &program_cmd_seq, .program = update_on_worker ? &program.impl() : nullptr};
            if (host_transfer_stats_->enabled() && !local_devices.empty()) {
                this->add_program_config_bytes(
                    local_devices.size() *
                    program_cmd_seq.get_one_shot_fetch_size(
                        dispatch_metadata.stall_first, dispatch_metadata.stall_before_program, true));
            }
            for (auto* device : local_devices) {
                write.device = device;
                program_writes_.push_back(write);
                program_write_device_ids_.push_back(device->id());
            }
        } else {
            this->write_program_commands_to_devices(
                local_devices, program_cmd_seq, dispatch_metadata.stall_first, dispatch_metadata.stall_before_program);
        }
        if (!covers_entire_mesh) {
            for (const auto* device : local_devices) {
                chip_ids_in_workload.insert(device->id());
            }
        }

        // Tag the host-side Tracy zone with the program's runtime_host_id so it pairs 1:1
        // with the device-side zones emitted by the real-time profiler.
#if defined(TRACY_ENABLE)
        if (tag_tracy_zones) {
            std::string msg = fmt::format("EnqueueProgram op_id={}", program.get_runtime_id());
            TracyMessage(msg.c_str(), msg.size());
        }
#endif
    }

    // Send go signals to devices not running a program to ensure consistent global state
    if (!covers_entire_mesh) {
        this->write_go_signal_sequences_to_unused_sub_grids(
            chip_ids_in_workload,
            sub_device_id,
            expected_num_workers_completed,
            mcast_go_signals,
            mcast_launch_msg_wptr,
            dispatch_metadata,
            FanOut);
    }

    if constexpr (FanOut) {
        const bool stall_first = dispatch_metadata.stall_first;
        const bool stall_before_program = dispatch_metadata.stall_before_program;
        const std::optional<uint32_t> go_signal_sync_count = config_ring_sync_count(dispatch_metadata);
        dispatch_thread_pool_->parallel_for(
            program_write_device_ids_,
            [this,
             stall_first,
             stall_before_program,
             mcast_launch_msg_wptr,
             expected_num_workers_completed,
             program_binary_status,
             sub_device_id,
             mcast_go_signals,
             go_signal_sync_count,
             &dispatch_metadata](size_t i) {
                const auto& write = program_writes_[i];
                HostCq& cq = host_cq(*write.device, id_);
                if (write.program_cmd_seq == nullptr) {
                    write_go_signal_sequence(
                        cq,
                        mesh_device_,
                        sub_device_id,
                        expected_num_workers_completed,
                        mcast_go_signals,
                        mcast_launch_msg_wptr,
                        dispatch_metadata,
                        go_signal_sync_count);
                    return;
                }
                static thread_local std::vector<RtaPatch> patches;
                patches.clear();
                if (write.resolved != nullptr) {
                    // The committed values, not the live ones: the setters rewrite the live values on every call, so
                    // each line a worker read would cost the caller a cache miss.
                    per_device_runtime_args_patches(*write.resolved, write.coord_index, patches, /*committed=*/true);
                }
                if (write.program != nullptr) {
                    program_dispatch::update_program_dispatch_commands_without_metadata(
                        *write.program,
                        *write.program_cmd_seq,
                        mcast_launch_msg_wptr,
                        expected_num_workers_completed,
                        dispatch_metadata,
                        program_binary_status);
                }
                // One hugepage write instead of one per fragment. Each worker packs (and patches) its own copy: a copy
                // packed by the caller would cost the caller a cache miss per line on its next enqueue.
                static thread_local vector_aligned<uint32_t> packed;
                static thread_local std::vector<program_dispatch::PackedCommandChunk> chunks;
                const auto size =
                    write.program_cmd_seq->get_one_shot_fetch_size(stall_first, stall_before_program, true);
                if (size <= write.program_cmd_seq->ctx->dispatch_mem_map().max_prefetch_command_size()) {
                    if (patches.empty()) {
                        program_dispatch::pack_program_command_sequence(
                            *write.program_cmd_seq, stall_first, stall_before_program, true, packed);
                    } else {
                        program_dispatch::pack_program_command_sequence(
                            *write.program_cmd_seq, stall_first, stall_before_program, true, packed, chunks);
                        for (const auto& patch : patches) {
                            const uint32_t bytes = patch.num_words * sizeof(uint32_t);
                            std::memcpy(
                                reinterpret_cast<uint8_t*>(packed.data()) +
                                    program_dispatch::packed_offset_of(chunks, patch.location, bytes),
                                patch.src,
                                bytes);
                        }
                    }
                    cq.issue_queue_reserve(size);
                    cq.cq_write(packed.data(), size, cq.issue_queue_write_ptr());
                    cq.publish(size);
                } else {
                    program_dispatch::write_program_command_sequence(
                        *write.program_cmd_seq, cq, stall_first, stall_before_program, true, patches, nullptr);
                }
            });
    }

    // Remember when this CrossNode launch will complete so a later re-enqueue of the
    // same program can wait only for that launch.
    for (const uint64_t program_id : cross_node_program_ids) {
        cross_node_program_completion_counts_[*sub_device_id][program_id] = updated_worker_counts.current;
    }
    // Increment Launch Message Buffer Write Pointers
    if (mcast_go_signals) {
        cq_shared_state_->worker_launch_message_buffer_state[*sub_device_id].inc_mcast_wptr(1);
    }
    // From the dispatcher's perspective, binaries are now committed to DRAM
    mesh_workload.impl().set_program_binary_status(mesh_device_id, ProgramBinaryStatus::Committed);
    mesh_workload.set_last_used_command_queue_for_testing(this);

    if (blocking) {
        this->finish_nolock({{sub_device_id}});
    }
}

void FDMeshCommandQueue::enqueue_write_shard_to_core(
    DeviceMemoryAddress address,
    const void* src,
    uint32_t size_bytes,
    bool blocking,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    TTZoneScopedD(DISPATCH);

    auto lock = lock_api_function_();
    if (!mesh_device_->impl().is_local(address.device_coord)) {
        return;
    }

    in_use_ = true;
    TT_FATAL(!trace_id_.has_value(), "Writes are not supported during trace capture.");
    ScopedTransferStats transfer_stats(
        *this,
        HostTransferCategory::CoreWriteFastDispatch,
        MeshCoordinateRange(address.device_coord),
        sub_device_ids,
        size_bytes);

    Device* device = mesh_device_->impl().get_device(address.device_coord);
    address.address = device_dispatch::add_bank_offset_to_address(device, address.virtual_core_coord, address.address);

    sub_device_ids = buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids);

    device_dispatch::write_to_core(
        device,
        address.virtual_core_coord,
        src,
        address.address,
        size_bytes,
        id_,
        expected_num_workers_completed_,
        sub_device_ids);
    transfer_stats.close();

    if (blocking) {
        this->finish_nolock(sub_device_ids);
    }
}

void FDMeshCommandQueue::enqueue_write_dram_core_counter(
    ttsl::Span<const DeviceMemoryAddress> targets,
    uint32_t value,
    bool blocking,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    TTZoneScopedD(DISPATCH);

    // No lock_api_function_() here: the caller (TensorPrefetcherManager) already holds
    // the MeshDevice api lock across this write and the sequence it is part of, and that lock is
    // non-recursive, so re-locking would self-deadlock. See the declaration's contract.

    if (!this->runs_dispatch_firmware()) {
        return;
    }

    in_use_ = true;
    TT_FATAL(!trace_id_.has_value(), "Writes are not supported during trace capture.");

    sub_device_ids = buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids);

    for (const auto& target : targets) {
        if (!mesh_device_->impl().is_local(target.device_coord)) {
            continue;
        }
        Device* device = mesh_device_->impl().get_device(target.device_coord);
        // target.address is the full device destination (the caller pre-applies the
        // DRAM L1 NOC offset). Use the unchecked write: the DRAM-banked bounds check
        // in write_to_core rejects programmable DRAM-core (DRISC) L1. `value` is copied
        // inline into the command region by write_to_core_unchecked before it returns.
        device_dispatch::write_to_core_unchecked(
            device,
            target.virtual_core_coord,
            &value,
            target.address,
            sizeof(value),
            id_,
            expected_num_workers_completed_,
            sub_device_ids);
    }

    if (blocking) {
        this->finish_nolock(sub_device_ids);
    }
}

void FDMeshCommandQueue::enqueue_read_shard_from_core(
    DeviceMemoryAddress address,
    void* dst,
    uint32_t size_bytes,
    bool blocking,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    TTZoneScopedD(DISPATCH);
    auto lock = lock_api_function_();

    if (!this->runs_dispatch_firmware()) {
        return;
    }

    if (!mesh_device_->impl().is_local(address.device_coord)) {
        return;
    }

    in_use_ = true;
    TT_FATAL(!trace_id_.has_value(), "Reads are not supported during trace capture.");
    ScopedTransferStats transfer_stats(
        *this,
        HostTransferCategory::CoreReadFastDispatch,
        MeshCoordinateRange(address.device_coord),
        sub_device_ids,
        size_bytes);

    Device* device = mesh_device_->impl().get_device(address.device_coord);
    address.address = device_dispatch::add_bank_offset_to_address(device, address.virtual_core_coord, address.address);

    device_dispatch::validate_core_read_write_bounds(device, address.virtual_core_coord, address.address, size_bytes);

    sub_device_ids = buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids);

    if (size_bytes > 0) {
        this->reset_prefetcher_cache_manager();
        device_dispatch::CoreReadDispatchParams dispatch_params{
            address.virtual_core_coord,
            address.address,
            size_bytes,
            device,
            id_,
            dispatch_core_type_,
            expected_num_workers_completed_,
            sub_device_ids};
        device_dispatch::issue_core_read_command_sequence(dispatch_params);
    }

    // With stats on, the end event has to be issued before the wait.
    const bool wait_after_stats = blocking && host_transfer_stats_->enabled();
    this->submit_core_data_memcpy_request(
        ReadCoreDataDescriptor(dst, size_bytes), device, blocking && !wait_after_stats, sub_device_ids);
    transfer_stats.close();
    if (wait_after_stats) {
        this->finish_nolock(sub_device_ids);
    }
}

void FDMeshCommandQueue::begin_transfer_stats(
    HostTransferCategory category,
    const std::optional<MeshCoordinateRange>& device_range,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    transfer_stats_events_ = this->runs_dispatch_firmware() && !trace_id_.has_value();
    if (!transfer_stats_events_) {
        return;
    }
    // The interval opens when the device has finished the work queued before the transfer, not when the host
    // enqueues it.
    this->record_event_to_host_nolock(
        sub_device_ids, device_range, [this, category](std::chrono::steady_clock::time_point time) {
            transfer_stats_start_ = time;
            host_transfer_stats_->begin(category);
        });
}

void FDMeshCommandQueue::end_transfer_stats(
    HostTransferCategory category,
    uint64_t bytes,
    const std::optional<MeshCoordinateRange>& device_range,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    if (!std::exchange(transfer_stats_events_, false)) {
        return;
    }
    // Completes once the device has consumed the transfer's commands, and for reads after the reader thread has
    // copied the data out, since the completion queue is read in order.
    this->record_event_to_host_nolock(
        sub_device_ids, device_range, [this, category, bytes](std::chrono::steady_clock::time_point time) {
            host_transfer_stats_->end(category, transfer_stats_start_, time, bytes);
        });
}

void FDMeshCommandQueue::throw_if_reader_failed() {
    if (!thread_exception_state_.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> exception_lock(exception_mutex_);
    if (thread_exception_ptr_) {
        std::rethrow_exception(thread_exception_ptr_);
    }
    // finish_nolock has already rethrown and cleared the exception; the reader thread has exited.
    TT_THROW("The completion queue reader thread stopped after an earlier error.");
}

void FDMeshCommandQueue::finish_nolock(ttsl::Span<const SubDeviceId> sub_device_ids) {
    ZoneScopedN("FDMeshCommandQueue::finish_nolock");

    if (!this->runs_dispatch_firmware()) {
        return;
    }

    if (tt::IsProgramRealtimeProfilerActive(mesh_device_->impl().get_context_id())) {
        for (const auto& sub_device_id : buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids)) {
            const uint32_t wait_count = expected_num_workers_completed_[*sub_device_id];
            for (auto* device : mesh_device_->impl().get_devices()) {
                write_rt_profiler_flush(host_cq(*device, id_), sub_device_id, wait_count);
            }
        }
    }

    // This thread waits right after this fan-out; polling dispatch workers would only slow that wait.
    auto event =
        this->record_event_to_host_nolock(sub_device_ids, std::nullopt, nullptr, ThreadPool::AfterFanOut::Park);

    std::unique_lock<std::mutex> lock(reads_processed_cv_mutex_);
    this->wait_for_outstanding_reads(lock);
    auto& sub_device_cq_owner = cq_shared_state_->sub_device_cq_owner;
    for (const auto& sub_device_id : buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids)) {
        sub_device_cq_owner[*sub_device_id].finished(this->id_);
    }

    if (should_handle_exception_.load()) {
        std::lock_guard<std::mutex> exception_lock(exception_mutex_);
        if (auto exception_ptr = thread_exception_ptr_) {
            thread_exception_ptr_ = nullptr;
            should_handle_exception_.store(false);
            num_outstanding_reads_.store(0);
            reads_processed_cv_.notify_all();
            lock.unlock();
            in_use_ = false;
            std::rethrow_exception(exception_ptr);
        }
    }
    this->throw_if_reader_failed();
}

void FDMeshCommandQueue::finish(ttsl::Span<const SubDeviceId> sub_device_ids) {
    ZoneScopedN("FDMeshCommandQueue::finish");
    ReleasedWorkloads released;
    auto lock = lock_api_function_();
    this->finish_nolock(sub_device_ids);

    {
        TTZoneScopedDN(RT_PROFILER, "RealtimeProfilerSyncCheck");
        mesh_device_->impl().trigger_realtime_profiler_sync_check();
    }

    // Barrier across all active hosts of the mesh
    active_distributed_context_->barrier();

    this->release_held_workloads_nolock(released, buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids));
}

void FDMeshCommandQueue::wait_for_held_workloads_nolock() { this->finish_nolock(mesh_device_->get_sub_device_ids()); }

const distributed::multihost::DistributedContext* FDMeshCommandQueue::distributed_context() const {
    return active_distributed_context_.get();
}

bool FDMeshCommandQueue::write_shard_to_device(
    const MeshBuffer& buffer,
    const MeshCoordinate& device_coord,
    const void* src,
    const std::optional<BufferRegion>& region,
    ttsl::Span<const SubDeviceId> sub_device_ids,
    std::shared_ptr<experimental::PinnedMemory> pinned_memory,
    const tt::tt_metal::CoreRangeSet* logical_core_filter,
    uint64_t host_page_stride) {
    if (!this->runs_dispatch_firmware()) {
        return false;
    }
    if (!mesh_device_->impl().is_local(device_coord)) {
        return false;
    }

    if (tt::tt_metal::GraphTracker::instance().hook_write_to_device(&buffer)) {
        return false;
    }

    TT_FATAL(!trace_id_.has_value(), "Writes are not supported during trace capture. trace id: {}", trace_id_.value());

    auto* device_buffer = buffer.get_device_buffer(device_coord);
    auto region_value = region.value_or(BufferRegion(0, device_buffer->size()));
    auto shard_view = device_buffer->impl().view(*device_buffer, region_value);
    if (host_transfer_stats_->enabled()) {
        this->count_transfer_bytes(host_bytes_written(*shard_view, region_value.size, logical_core_filter));
    }

#if defined(TT_UMD_BUILD_SIMULATION)
    const tt_sim::DirectWriteGuard tt_sim_direct_write_guard{
        .target = this->get_target_device_type(),
        .cq_idle = !in_use_.load(std::memory_order_acquire),
        .rtoptions = &mesh_device_->impl().metal_env().get_rtoptions(),
    };
    if (host_page_stride == 0 &&
        tt_sim::try_direct_write(tt_sim_direct_write_guard, *shard_view, src, region_value, logical_core_filter)) {
        return false;
    }
#endif

    in_use_ = true;
    sub_device_ids = buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids);
    return buffer_dispatch::write_to_device_buffer(
        src,
        *shard_view,
        id_,
        expected_num_workers_completed_,
        this->dispatch_core_type(),
        sub_device_ids,
        pinned_memory,
        logical_core_filter,
        host_page_stride);
}

void FDMeshCommandQueue::read_shard_from_device(
    const MeshBuffer& buffer,
    const MeshCoordinate& device_coord,
    void* dst,
    std::shared_ptr<experimental::PinnedMemory> pinned_memory,
    const std::optional<BufferRegion>& region,
    std::unordered_map<IDevice*, uint32_t>& num_txns_per_device,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    if (!mesh_device_->impl().is_local(device_coord)) {
        return;
    }

    if (tt::tt_metal::GraphTracker::instance().hook_read_from_device(&buffer)) {
        return;
    }

    in_use_ = true;
    TT_FATAL(!trace_id_.has_value(), "Reads are not supported during trace capture.");

    auto* device_buffer = buffer.get_device_buffer(device_coord);
    auto shard_view =
        device_buffer->impl().view(*device_buffer, region.value_or(BufferRegion(0, device_buffer->size())));
    this->count_transfer_bytes(shard_view->size());

    auto* device = shard_view->device();
    sub_device_ids = buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids);

    if (is_sharded(shard_view->buffer_layout())) {
        auto dispatch_params = buffer_dispatch::initialize_sharded_buf_read_dispatch_params(
            *shard_view, id_, expected_num_workers_completed_);
        const auto& cores = dispatch_params.buffer_page_mapping->all_cores;
        auto& read_descriptor_queue = this->get_read_descriptor_queue(device);
        // Pushed one behind, so that the last descriptor of the read can own the mapping.
        std::optional<ReadBufferDescriptor> pending;
        for (uint32_t core_id = 0; core_id < shard_view->num_cores(); ++core_id) {
            for (const auto& core_page_mapping : dispatch_params.buffer_page_mapping->core_page_mappings[core_id]) {
                buffer_dispatch::copy_sharded_buffer_from_core_to_completion_queue(
                    core_id,
                    core_page_mapping,
                    *shard_view,
                    dispatch_params,
                    sub_device_ids,
                    cores[core_id],
                    this->dispatch_core_type());
                if (dispatch_params.pages_per_txn > 0) {
                    num_txns_per_device[device]++;
                    if (pending) {
                        read_descriptor_queue.push(std::move(*pending));
                    }
                    pending =
                        buffer_dispatch::generate_sharded_buffer_read_descriptor(dst, dispatch_params, *shard_view);
                }
            }
        }
        if (pending) {
            pending->buffer_page_mapping = dispatch_params.buffer_page_mapping;
            read_descriptor_queue.push(std::move(*pending));
        }
    } else {
        buffer_dispatch::BufferReadDispatchParams dispatch_params =
            buffer_dispatch::initialize_interleaved_buf_read_dispatch_params(
                *shard_view, id_, expected_num_workers_completed_);

        buffer_dispatch::copy_interleaved_buffer_to_completion_queue(
            dispatch_params, *shard_view, sub_device_ids, this->dispatch_core_type(), dst, pinned_memory);
        if ((dispatch_params.pages_per_txn > 0) && (dispatch_params.requires_completion_read)) {
            num_txns_per_device[device]++;
            auto& read_descriptor_queue = this->get_read_descriptor_queue(device);
            read_descriptor_queue.push(
                buffer_dispatch::generate_interleaved_buffer_read_descriptor(dst, dispatch_params, *shard_view));
        }
    }
}

void FDMeshCommandQueue::increment_num_entries_in_completion_queue() {
    {
        std::lock_guard lock(reader_thread_cv_mutex_);
        num_outstanding_reads_++;
        reader_thread_cv_.notify_one();
    }
}

void FDMeshCommandQueue::submit_memcpy_request(
    std::unordered_map<IDevice*, uint32_t>& num_txns_per_device,
    bool blocking,
    std::vector<MemoryPin> memory_pins) {
    completion_queue_reads_.push(std::make_shared<MeshCompletionReaderVariant>(
        std::in_place_type<MeshBufferReadDescriptor>,
        std::move(num_txns_per_device),
        std::move(memory_pins)));

    this->increment_num_entries_in_completion_queue();

    if (blocking) {
        this->finish_nolock();
    }
}

void FDMeshCommandQueue::submit_core_data_memcpy_request(
    const ReadCoreDataDescriptor& read_descriptor,
    Device* device,
    bool blocking,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    completion_queue_reads_.push(std::make_shared<MeshCompletionReaderVariant>(
        std::in_place_type<MeshCoreDataReadDescriptor>, read_descriptor, device));
    this->increment_num_entries_in_completion_queue();

    if (blocking) {
        this->finish_nolock(sub_device_ids);
    }
}

MeshEvent FDMeshCommandQueue::enqueue_record_event_helper(
    ttsl::Span<const SubDeviceId> sub_device_ids,
    bool notify_host,
    const std::optional<MeshCoordinateRange>& device_range,
    ThreadPool::AfterFanOut after) {
    if (!this->runs_dispatch_firmware()) {
        // Return a dummy event for mock devices
        return MeshEvent(0, *this, device_range.value_or(MeshCoordinateRange(mesh_device_->shape())));
    }

    in_use_ = true;
    TT_FATAL(!trace_id_.has_value(), "Event Synchronization is not supported during trace capture.");

    auto event = MeshEvent(++last_event_id_, *this, device_range.value_or(MeshCoordinateRange(mesh_device_->shape())));

    sub_device_ids = buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids);
    auto dispatch_lambda = [this, &event, &sub_device_ids, notify_host](const MeshCoordinate& coord) {
        event_dispatch::issue_record_event_commands(
            mesh_device_,
            mesh_device_->impl().get_device(coord)->id(),
            event.impl().id(),
            host_cq(*mesh_device_->impl().get_device(coord), id_),
            mesh_device_->num_hw_cqs(),
            sub_device_ids,
            expected_num_workers_completed_,
            notify_host);
    };

    std::vector<MeshCoordinate> coords;
    std::vector<uint32_t> device_ids;
    for_each_local(mesh_device_, event.impl().device_range(), [&](const auto& coord) {
        coords.push_back(coord);
        device_ids.push_back(mesh_device_->impl().get_device(coord)->id());
    });
    dispatch_thread_pool_->parallel_for(
        device_ids, [&dispatch_lambda, &coords](size_t i) { dispatch_lambda(coords[i]); }, after);
    return event;
}

MeshEvent FDMeshCommandQueue::enqueue_record_event(
    ttsl::Span<const SubDeviceId> sub_device_ids, const std::optional<MeshCoordinateRange>& device_range) {
    auto lock = lock_api_function_();
    auto& sub_device_cq_owner = cq_shared_state_->sub_device_cq_owner;

    MeshEvent event = this->enqueue_record_event_helper(sub_device_ids, /*notify_host=*/false, device_range);
    for (const auto& sub_device_id : buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids)) {
        auto& sub_device_entry = sub_device_cq_owner[*sub_device_id];
        sub_device_entry.recorded_event(event.impl().id(), event.impl().mesh_cq_id());
    }
    return event;
}

MeshEvent FDMeshCommandQueue::enqueue_record_event_to_host_nolock(
    ttsl::Span<const SubDeviceId> sub_device_ids, const std::optional<MeshCoordinateRange>& device_range) {
    return this->record_event_to_host_nolock(sub_device_ids, device_range, nullptr);
}

MeshEvent FDMeshCommandQueue::enqueue_held_completion_event_nolock(SubDeviceId sub_device_id) {
    const std::array sub_device_ids{sub_device_id};
    return this->record_event_to_host_nolock(
        sub_device_ids, std::nullopt, nullptr, ThreadPool::AfterFanOut::Spin, /*update_cq_ownership=*/false);
}

MeshEvent FDMeshCommandQueue::record_event_to_host_nolock(
    ttsl::Span<const SubDeviceId> sub_device_ids,
    const std::optional<MeshCoordinateRange>& device_range,
    std::function<void(std::chrono::steady_clock::time_point)> on_complete,
    ThreadPool::AfterFanOut after,
    bool update_cq_ownership) {
    auto event = this->enqueue_record_event_helper(sub_device_ids, /*notify_host=*/true, device_range, after);
    completion_queue_reads_.push(std::make_shared<MeshCompletionReaderVariant>(
        std::in_place_type<MeshReadEventDescriptor>,
        ReadEventDescriptor(event.impl().id()),
        mesh_device_->impl().get_local_devices(event.impl().device_range()),
        std::move(on_complete)));
    this->increment_num_entries_in_completion_queue();
    if (update_cq_ownership) {
        auto& sub_device_cq_owner = cq_shared_state_->sub_device_cq_owner;
        for (const auto& sub_device_id : buffer_dispatch::select_sub_device_ids(mesh_device_, sub_device_ids)) {
            auto& sub_device_entry = sub_device_cq_owner[*sub_device_id];
            sub_device_entry.recorded_event(event.impl().id(), event.impl().mesh_cq_id());
        }
    }
    return event;
}

MeshEvent FDMeshCommandQueue::enqueue_record_event_to_host(
    ttsl::Span<const SubDeviceId> sub_device_ids, const std::optional<MeshCoordinateRange>& device_range) {
    auto lock = lock_api_function_();
    return this->enqueue_record_event_to_host_nolock(sub_device_ids, device_range);
}

void FDMeshCommandQueue::enqueue_wait_for_event(const MeshEvent& sync_event) {
    auto lock = lock_api_function_();
    in_use_ = true;
    TT_FATAL(!trace_id_.has_value(), "Event Synchronization is not supported during trace capture.");
    static thread_local std::vector<Device*> devices;
    devices.clear();
    for_each_local(mesh_device_, sync_event.impl().device_range(), [&](const auto& coord) {
        devices.push_back(mesh_device_->impl().get_device(coord));
    });
    for_each_device(
        *dispatch_thread_pool_,
        mesh_device_->impl().metal_env().get_rtoptions().get_workload_fan_out(),
        devices,
        [&](Device& device) {
            event_dispatch::issue_wait_for_event_commands(
                host_cq(device, id_), sync_event.impl().mesh_cq_id(), sync_event.impl().id());
        });
    auto& sub_device_cq_owner = cq_shared_state_->sub_device_cq_owner;
    for (auto& sub_device_entry : sub_device_cq_owner) {
        sub_device_entry.waited_for_event(sync_event.impl().id(), sync_event.impl().mesh_cq_id(), this->id_);
    }
}

void FDMeshCommandQueue::read_completion_queue() {
    if (!this->runs_dispatch_firmware()) {
        return;
    }

    while (!thread_exception_state_.load() && !exit_condition_.load()) {
        try {
            {
                std::unique_lock<std::mutex> lock(reader_thread_cv_mutex_);
                reader_thread_cv_.wait(lock, [this] { return num_outstanding_reads_ or exit_condition_; });
            }
            if (exit_condition_) {
                return;
            }

            uint32_t num_reads = num_outstanding_reads_.load();
            for (uint32_t i = 0; i < num_reads; i++) {
                if (thread_exception_state_.load() || exit_condition_.load()) {
                    return;
                }
                auto mesh_read_descriptor = *(completion_queue_reads_.pop());
                std::visit(
                    [&](auto&& mesh_read_descriptor) {
                        using T = std::decay_t<decltype(mesh_read_descriptor)>;
                        if constexpr (std::is_same_v<T, MeshBufferReadDescriptor>) {
                            this->copy_buffer_data_to_user_space(mesh_read_descriptor);
                        } else if constexpr (std::is_same_v<T, MeshReadEventDescriptor>) {
                            this->read_completion_queue_event(mesh_read_descriptor);
                            if (mesh_read_descriptor.on_complete && !exit_condition_.load()) {
                                mesh_read_descriptor.on_complete(std::chrono::steady_clock::now());
                            }
                        } else {
                            this->read_l1_data_from_completion_queue(mesh_read_descriptor);
                        }
                    },
                    mesh_read_descriptor);
            }
            if (thread_exception_state_.load() || exit_condition_.load()) {
                return;
            }
            std::unique_lock<std::mutex> lock(reads_processed_cv_mutex_);
            num_outstanding_reads_.fetch_sub(num_reads);
            if (num_outstanding_reads_ == 0) {
                reads_processed_cv_.notify_one();
            }
        } catch (const std::exception&) {
            // Unrecoverable error (device hung, timeout, or other exception). Clean up state and let the main
            // thread handle it via the stored exception pointer.
            {
                std::lock_guard<std::mutex> exception_lock(exception_mutex_);
                thread_exception_ptr_ = std::current_exception();
                should_handle_exception_.store(true);
            }

            thread_exception_state_.store(true);
            exit_condition_.store(true);
            num_outstanding_reads_.store(0);
            reads_processed_cv_.notify_all();
            completion_queue_reads_.clear();
            reader_thread_cv_.notify_all();
            return;
        }
    }
}

MultiProducerSingleConsumerQueue<ReadBufferDescriptor>& FDMeshCommandQueue::get_read_descriptor_queue(IDevice* device) {
    return *(read_descriptors_[device->id()]);
}

void FDMeshCommandQueue::copy_buffer_data_to_user_space(MeshBufferReadDescriptor& read_buffer_descriptor) {
    auto reader_lambda = [this](IDevice* device, uint32_t num_reads) {
        auto& read_descriptor_queue = this->get_read_descriptor_queue(device);
        for (int i = 0; i < num_reads; i++) {
            buffer_dispatch::copy_completion_queue_data_into_user_space(
                read_descriptor_queue.pop(), host_cq(*device, id_), exit_condition_);
        }
    };

    {
        // The reader_thread_pool is a shared resource between command queues.
        // It must be used inside a critical section. Performance-wise, this is
        // okay, since workloads don't require issuing simultaneous reads on different
        // MeshCQs. If such an access pattern is used, the reads will be serialized
        // on host across MeshCQs. This is still better than independent reader threads
        // per MeshCQ (since we run out of host resources with 2 reader threads per
        // physical device).
        std::lock_guard<std::mutex> lock(reader_thread_pool_mutex_);
        std::vector<std::pair<IDevice*, uint32_t>> reads(
            read_buffer_descriptor.num_reads_per_dev.begin(), read_buffer_descriptor.num_reads_per_dev.end());
        std::vector<uint32_t> device_ids;
        device_ids.reserve(reads.size());
        for (const auto& [device, num_reads] : reads) {
            device_ids.push_back(device->id());
        }
        reader_thread_pool_->parallel_for(
            device_ids, [&reader_lambda, &reads](size_t i) { reader_lambda(reads[i].first, reads[i].second); });
    }
}

void FDMeshCommandQueue::read_completion_queue_event(MeshReadEventDescriptor& read_event_descriptor) {
    for (Device* device : read_event_descriptor.devices) {
        HostCq& cq = host_cq(*device, id_);
        cq.completion_queue_wait_front(exit_condition_);

        if (exit_condition_.load()) {
            return;
        }
        event_dispatch::read_events_from_completion_queue(read_event_descriptor.single_device_descriptor, cq);
    }
}

void FDMeshCommandQueue::read_l1_data_from_completion_queue(MeshCoreDataReadDescriptor& read_l1_data_descriptor) {
    device_dispatch::read_core_data_from_completion_queue(
        read_l1_data_descriptor.single_core_descriptor, host_cq(*read_l1_data_descriptor.device, id_), exit_condition_);
}

void FDMeshCommandQueue::reset_worker_state(
    bool reset_launch_msg_state,
    uint32_t num_sub_devices,
    const std::vector<std::pair<CoreRangeSet, uint32_t>>& core_go_message_mapping,
    ttsl::Span<const uint32_t> workers_per_sub_device) {
    TT_FATAL(!any_cq_capturing_trace(), "Cannot reset worker state during trace capture");
    // The launch message ring buffer and the worker GO mailboxes are shared across hardware CQs, and only the
    // CQ that is passed reset_launch_msg_state resets them. Nothing orders that reset against worker programs
    // still outstanding on the other CQs, so drain this CQ before the resetting CQ remaps the mailboxes. The
    // caller holds the MeshDevice api lock, hence the nolock variant. Note that this must happen before
    // sub_device_cq_owner is resized: finish_nolock indexes it with the currently active sub device ids.
    if (!reset_launch_msg_state && in_use_) {
        this->finish_nolock();
    }
    cq_shared_state_->sub_device_cq_owner.clear();
    cq_shared_state_->sub_device_cq_owner.resize(num_sub_devices);
    in_use_ = true;
    const auto devices = mesh_device_->impl().get_devices();
    auto cached =
        std::find_if(sub_device_setup_commands_.begin(), sub_device_setup_commands_.end(), [&](const auto& entry) {
            return entry.devices == devices && entry.reset_launch_msg_state == reset_launch_msg_state &&
                   std::equal(
                       entry.workers.begin(),
                       entry.workers.end(),
                       workers_per_sub_device.begin(),
                       workers_per_sub_device.end()) &&
                   entry.core_mapping == core_go_message_mapping;
        });
    if (cached == sub_device_setup_commands_.end()) {
        SubDeviceSetupCommands entry{
            .devices = devices,
            .workers = {workers_per_sub_device.begin(), workers_per_sub_device.end()},
            .core_mapping = core_go_message_mapping,
            .reset_launch_msg_state = reset_launch_msg_state,
            .device_batches = {}};
        entry.device_batches.reserve(devices.size());
        for (auto* device : devices) {
            entry.device_batches.push_back(program_dispatch::build_sub_device_setup_commands(
                static_cast<Device*>(device),  // NOLINT(cppcoreguidelines-pro-type-static-cast-downcast)
                workers_per_sub_device,
                core_go_message_mapping,
                reset_launch_msg_state));
        }
        if (sub_device_setup_commands_.size() == max_sub_device_setup_cache_entries) {
            sub_device_setup_commands_.pop_back();
        }
        sub_device_setup_commands_.push_back(std::move(entry));
        cached = std::prev(sub_device_setup_commands_.end());
    }
    std::rotate(sub_device_setup_commands_.begin(), cached, std::next(cached));
    cached = sub_device_setup_commands_.begin();
    for (size_t i = 0; i < devices.size(); ++i) {
        // Old-manager completion counts remain dynamic. The cached tail still resets GO mailboxes
        // and retains all barriers; batching changes only host submission granularity.
        program_dispatch::reset_worker_dispatch_state_on_device(
            mesh_device_,
            host_cq(*devices[i], id_),
            expected_num_workers_completed_,
            cq_shared_state_->worker_launch_message_buffer_state,
            reset_launch_msg_state,
            cached->device_batches[i]);
    }
    program_dispatch::reset_config_buf_mgrs_and_expected_workers(
        mesh_device_->impl().metal_env().get_hal(),
        config_buffer_mgr_,
        expected_num_workers_completed_,
        mesh_device_->num_sub_devices(),
        mesh_device_->allocator_impl()->get_config().l1_unreserved_base);
    if (reset_launch_msg_state) {
        std::for_each(
            this->cq_shared_state_->worker_launch_message_buffer_state.begin(),
            this->cq_shared_state_->worker_launch_message_buffer_state.begin() + num_sub_devices,
            std::mem_fn(&LaunchMessageRingBufferState::reset));
    }
}

void FDMeshCommandQueue::add_program_config_bytes(uint64_t bytes) {
    if (this->runs_dispatch_firmware()) {
        host_transfer_stats_->add_bytes(HostTransferCategory::ProgramConfigFastDispatch, bytes);
    }
}

void FDMeshCommandQueue::write_program_commands_to_devices(
    const std::vector<Device*>& devices,
    ProgramCommandSequence& program_cmd_seq,
    bool stall_first,
    bool stall_before_program) {
    if (host_transfer_stats_->enabled() && !devices.empty()) {
        this->add_program_config_bytes(
            devices.size() * program_cmd_seq.get_one_shot_fetch_size(stall_first, stall_before_program, true));
    }
    if (devices.size() > 1) {
        const auto size = program_cmd_seq.get_one_shot_fetch_size(stall_first, stall_before_program, true);
        if (size <= program_cmd_seq.ctx->dispatch_mem_map().max_prefetch_command_size()) {
            // Every local device receives the same bytes. Pack the fragments once before the device copies.
            static thread_local vector_aligned<uint32_t> packed;
            program_dispatch::pack_program_command_sequence(
                program_cmd_seq, stall_first, stall_before_program, true, packed);
            for (auto* device : devices) {
                HostCq& cq = host_cq(*device, id_);
                cq.issue_queue_reserve(size);
                cq.cq_write(packed.data(), size, cq.issue_queue_write_ptr());
                cq.publish(size);
            }
            return;
        }
    }
    for (auto* device : devices) {
        program_dispatch::write_program_command_sequence(
            program_cmd_seq, host_cq(*device, id_), stall_first, stall_before_program);
    }
}

namespace {

// Brings `per_device`'s device images up to date with `packed` (the program's packed command): rebuilt when the
// command layout, the fields, their values or the devices changed, or when a word under a field changed in the packed
// command; otherwise the words that changed since the last enqueue (dispatch addresses, the program's own args) are
// copied into every image.
const PerDeviceRuntimeArgs::DeviceImages& update_device_images(
    const PerDeviceRuntimeArgs& per_device,
    const std::vector<ResolvedPerDeviceRuntimeArgsField>& resolved,
    const ProgramCommandSequence& sequence,
    bool stall_first,
    bool stall_before_program,
    const vector_aligned<uint32_t>& packed,
    const std::vector<program_dispatch::PackedCommandChunk>& chunks,
    const std::vector<std::pair<uint32_t, Device*>>& local_devices) {
    auto& images = per_device.device_images;
    const auto size_words = static_cast<uint32_t>(packed.size());
    bool valid = images.assembly_id != 0 && images.assembly_id == sequence.assembly_id &&
                 images.generation == per_device.generation && images.values_version == per_device.values_version &&
                 images.stall_first == stall_first && images.stall_before_program == stall_before_program &&
                 images.size_words == size_words && images.coord_indices.size() == local_devices.size();
    for (size_t d = 0; valid && d < local_devices.size(); ++d) {
        valid = images.coord_indices[d] == local_devices[d].first;
    }
    if (valid) {
        // the words that changed since the images were brought up to date; any under a field forces a rebuild
        static thread_local std::vector<uint32_t> changed;
        changed.clear();
        const uint32_t* now = packed.data() + images.begin;
        constexpr uint32_t kBlock = 64;
        for (uint32_t b = 0; valid && b < images.words; b += kBlock) {
            const uint32_t n = std::min(kBlock, images.words - b);
            if (std::memcmp(now + b, images.snapshot.data() + b, n * sizeof(uint32_t)) == 0) {
                continue;
            }
            for (uint32_t w = b; w < b + n; ++w) {
                if (now[w] != images.snapshot[w]) {
                    if (images.in_field[w]) {
                        valid = false;
                        break;
                    }
                    changed.push_back(w);
                }
            }
        }
        if (valid && changed.size() <= images.words / 8) {
            for (const uint32_t w : changed) {
                images.snapshot[w] = now[w];
                for (size_t d = 0; d < local_devices.size(); ++d) {
                    images.images[d * images.words + w] = now[w];
                }
            }
            return images;
        }
    }

    // rebuild
    images.rebuilds++;
    static thread_local std::vector<uint32_t> offsets;  // word offset of each resolved field in `packed`
    offsets.resize(resolved.size());
    uint32_t begin = size_words;
    uint32_t end = 0;
    for (size_t i = 0; i < resolved.size(); ++i) {
        const uint32_t words = resolved[i].field->num_words;
        offsets[i] = program_dispatch::packed_offset_of(chunks, resolved[i].location, words * sizeof(uint32_t)) /
                     static_cast<uint32_t>(sizeof(uint32_t));
        begin = std::min(begin, offsets[i]);
        end = std::max(end, offsets[i] + words);
    }
    if (resolved.empty()) {
        begin = end = 0;
    }
    // whole 64 B blocks, so the device writes keep their alignment
    constexpr uint32_t kAlignWords = 16;
    begin = begin / kAlignWords * kAlignWords;
    end = std::min(size_words, (end + kAlignWords - 1) / kAlignWords * kAlignWords);
    images.assembly_id = sequence.assembly_id;
    images.generation = per_device.generation;
    images.values_version = per_device.values_version;
    images.stall_first = stall_first;
    images.stall_before_program = stall_before_program;
    images.size_words = size_words;
    images.coord_indices.clear();
    for (const auto& [coord_index, device] : local_devices) {
        images.coord_indices.push_back(coord_index);
    }
    images.begin = begin;
    images.words = end - begin;
    images.snapshot.assign(packed.data() + begin, packed.data() + end);
    images.in_field.assign(images.words, 0);
    for (size_t i = 0; i < resolved.size(); ++i) {
        std::fill_n(images.in_field.begin() + (offsets[i] - begin), resolved[i].field->num_words, 1);
    }
    images.images.resize(local_devices.size() * images.words);
    for (size_t d = 0; d < local_devices.size(); ++d) {
        uint32_t* image = images.images.data() + d * images.words;
        std::copy(images.snapshot.begin(), images.snapshot.end(), image);
        const uint32_t coord_index = local_devices[d].first;
        for (size_t i = 0; i < resolved.size(); ++i) {
            const auto* field = resolved[i].field;
            if (field->present[coord_index] != 0) {
                std::copy_n(
                    field->values.data() + static_cast<size_t>(coord_index) * field->num_words,
                    field->num_words,
                    image + (offsets[i] - begin));
            }
        }
    }
    return images;
}

}  // namespace

void FDMeshCommandQueue::write_program_commands_to_devices(
    const MeshCoordinateRange& device_range,
    ProgramCommandSequence& program_cmd_seq,
    bool stall_first,
    bool stall_before_program,
    const PerDeviceRuntimeArgs& per_device_runtime_args,
    const std::vector<ResolvedPerDeviceRuntimeArgsField>& resolved,
    bool fan_out) {
    static thread_local std::vector<std::pair<uint32_t, Device*>> local_devices;  // (coordinate index, device)
    local_devices.clear();
    // The mesh device caches the range's local devices in range order: when all are local, the index is the position.
    const auto& cached_local_devices = mesh_device_->impl().get_local_devices(device_range);
    if (cached_local_devices.size() == device_range.shape().mesh_size()) {
        for (uint32_t i = 0; i < cached_local_devices.size(); ++i) {
            local_devices.emplace_back(i, cached_local_devices[i]);
        }
    } else {
        for (const auto& coord : device_range) {
            if (mesh_device_->impl().is_local(coord)) {
                local_devices.emplace_back(
                    coordinate_index_in_range(device_range, coord),
                    static_cast<Device*>(mesh_device_->impl().get_device(coord)));  // NOLINT
            }
        }
    }
    if (local_devices.empty()) {
        return;
    }
    const auto size = program_cmd_seq.get_one_shot_fetch_size(stall_first, stall_before_program, true);
    if (host_transfer_stats_->enabled()) {
        if (this->runs_dispatch_firmware()) {
            host_transfer_stats_->add_bytes(
                HostTransferCategory::ProgramConfigFastDispatch, local_devices.size() * size);
        }
    }
    if (fan_out) {
        for (const auto& [coord_index, device] : local_devices) {
            program_writes_.push_back(ProgramWrite{
                .device = device,
                .program_cmd_seq = &program_cmd_seq,
                .resolved = &resolved,
                .coord_index = coord_index});
            program_write_device_ids_.push_back(device->id());
        }
        return;
    }
    static thread_local std::vector<RtaPatch> patches;
    if (local_devices.size() > 1 && size <= program_cmd_seq.ctx->dispatch_mem_map().max_prefetch_command_size()) {
        // Pack once; each device's command is the packed prefix, that device's copy of the region holding the
        // fields, and the packed suffix (see PerDeviceRuntimeArgs::DeviceImages).
        static thread_local vector_aligned<uint32_t> packed;
        static thread_local std::vector<program_dispatch::PackedCommandChunk> chunks;
        program_dispatch::pack_program_command_sequence(
            program_cmd_seq, stall_first, stall_before_program, true, packed, chunks);
        const auto& images = update_device_images(
            per_device_runtime_args,
            resolved,
            program_cmd_seq,
            stall_first,
            stall_before_program,
            packed,
            chunks,
            local_devices);
        const uint32_t prefix_bytes = images.begin * sizeof(uint32_t);
        const uint32_t region_bytes = images.words * sizeof(uint32_t);
        const uint32_t suffix_bytes = size - prefix_bytes - region_bytes;
        for (size_t d = 0; d < local_devices.size(); ++d) {
            HostCq& cq = host_cq(*local_devices[d].second, id_);
            cq.issue_queue_reserve(size);
            const uint32_t write_ptr = cq.issue_queue_write_ptr();
            if (prefix_bytes) {
                cq.cq_write(packed.data(), prefix_bytes, write_ptr);
            }
            if (region_bytes) {
                cq.cq_write(images.images.data() + d * images.words, region_bytes, write_ptr + prefix_bytes);
            }
            if (suffix_bytes) {
                cq.cq_write(
                    packed.data() + images.begin + images.words, suffix_bytes, write_ptr + prefix_bytes + region_bytes);
            }
            cq.publish(size);
        }
        return;
    }
    for (const auto& [coord_index, device] : local_devices) {
        per_device_runtime_args_patches(resolved, coord_index, patches);
        program_dispatch::write_program_command_sequence(
            program_cmd_seq, host_cq(*device, id_), stall_first, stall_before_program, true, patches, nullptr);
    }
}

void FDMeshCommandQueue::write_go_signal_sequences_to_unused_sub_grids(
    const std::unordered_set<uint32_t>& chip_ids_in_workload,
    const SubDeviceId& sub_device_id,
    uint32_t expected_num_workers_completed,
    bool mcast_go_signals,
    uint32_t go_ring_slot,
    const program_dispatch::ProgramDispatchMetadata& dispatch_md,
    bool fan_out) {
    const std::optional<uint32_t> sync_count = config_ring_sync_count(dispatch_md);
    for (auto& device : mesh_device_->impl().get_devices()) {
        if (!chip_ids_in_workload.contains(device->id())) {
            if (fan_out) {
                program_writes_.push_back(ProgramWrite{.device = device});
                program_write_device_ids_.push_back(device->id());
                continue;
            }
            write_go_signal_sequence(
                host_cq(*device, id_),
                mesh_device_,
                sub_device_id,
                expected_num_workers_completed,
                mcast_go_signals,
                go_ring_slot,
                dispatch_md,
                sync_count);
        }
    }
}

void FDMeshCommandQueue::enqueue_trace(const MeshTraceId& trace_id, bool blocking) {
    auto lock = lock_api_function_();
    TT_FATAL(!trace_id_.has_value(), "Trace replay is not supported during trace capture.");
    auto trace_inst = mesh_device_->get_mesh_trace(trace_id);
    if (::tt::tt_metal::trace_allocation_tracking_enabled()) {
        ::tt::tt_metal::detail::verify_no_service_cores_claimed(
            *mesh_device_, trace_inst->desc->recorded_cores, "Trace replay");
        ::tt::tt_metal::detail::verify_ephemeral_l1_footprints(
            *mesh_device_, trace_inst->desc->ephemeral_l1_footprints, "Trace replay", /*ignore_corruptible=*/true);
    }
    // Re-send any Tensor prefetcher requests captured during this trace's capture, after validation
    // succeeds under the API lock so a rejected trace never queues requests without its consumers.
    mesh_device_->impl().replay_tensor_prefetcher_trace(trace_id);
    in_use_ = true;
    submit_replay_buffer(trace_inst->desc->descriptors, trace_inst->desc->sub_device_ids, *trace_inst->mesh_buffer);
    if (blocking) {
        this->finish_nolock();
    }
}

void FDMeshCommandQueue::enqueue_command_list(
    const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& worker_descriptors,
    const std::vector<SubDeviceId>& sub_device_ids,
    const MeshBuffer& buffer,
    SubDeviceManagerId sub_device_manager_id,
    bool blocking,
    const std::function<void()>& before_submit) {
    auto lock = lock_api_function_();
    TT_FATAL(!trace_id_.has_value(), "Command-list replay is not supported during trace capture.");
    TT_FATAL(
        mesh_device_->get_active_sub_device_manager_id() == sub_device_manager_id,
        "The active sub-device manager changed after the command list was built");
    if (before_submit) {
        before_submit();
    }
    in_use_ = true;
    submit_replay_buffer(worker_descriptors, sub_device_ids, buffer);
    if (blocking) {
        this->finish_nolock();
    }
}

void FDMeshCommandQueue::enqueue_command_list_patch(
    const MeshBuffer& buffer, ttsl::Span<const MeshBufferPatch> patches) {
    TTZoneScopedD(DISPATCH);
    auto lock = lock_api_function_();
    TT_FATAL(!trace_id_.has_value(), "Command-list patches are not supported during trace capture.");
    if (!this->runs_dispatch_firmware()) {
        return;
    }

    auto& metal_ctx = mesh_device_->impl().metal_context();
    const uint32_t page_size = buffer.page_size();

    const uint32_t dram_alignment = metal_ctx.hal().get_alignment(HalMemType::DRAM);
    const DeviceAddr buffer_size = buffer.device_local_size();
    for (const auto& patch : patches) {
        const uint32_t size_bytes = patch.data.size() * sizeof(uint32_t);
        TT_FATAL(
            size_bytes > 0 && patch.offset % dram_alignment == 0 && size_bytes % dram_alignment == 0 &&
                patch.offset / page_size == (patch.offset + size_bytes - 1) / page_size &&
                patch.offset + size_bytes <= buffer_size,
            "Command-list patch at offset {} of {} bytes must be DRAM-aligned and lie within one page of its buffer",
            patch.offset,
            size_bytes);
    }

    const uint32_t num_banks = mesh_device_->allocator()->get_num_banks(buffer.device_local_config().buffer_type);
    const uint32_t max_command_size = metal_ctx.dispatch_mem_map().max_prefetch_command_size();
    const uint32_t stall_size = [&] {
        DeviceCommandCalculator calculator(metal_ctx);
        calculator.add_dispatch_wait_with_prefetch_stall();
        return calculator.write_offset_bytes();
    }();

    struct BankDestination {
        uint32_t noc_xy = 0;
        DeviceAddr base_address = 0;
    };
    std::vector<std::optional<BankDestination>> bank_destinations;
    std::vector<std::reference_wrapper<const MeshBufferPatch>> device_patches;
    in_use_ = true;
    for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
        if (!mesh_device_->impl().is_local(coord)) {
            continue;
        }
        device_patches.clear();
        for (const auto& patch : patches) {
            if (patch.device_range.contains(coord)) {
                device_patches.push_back(std::cref(patch));
            }
        }
        if (device_patches.empty()) {
            continue;
        }

        IDevice& device = *mesh_device_->impl().get_device(coord);
        const Buffer& device_buffer = *buffer.get_device_buffer(coord);
        const DeviceAddr aligned_page_size = device_buffer.aligned_page_size();
        HostCq& cq = host_cq(device, id_);
        bank_destinations.assign(num_banks, std::nullopt);

        // Returns the NOC endpoint and address of a byte offset in the buffer, resolving each bank once per device.
        auto dram_destination_of_offset = [&](uint32_t offset) -> std::pair<uint32_t, DeviceAddr> {
            const uint32_t page = offset / page_size;
            const uint32_t bank = page % num_banks;
            auto& cached_destination = bank_destinations[bank];
            if (!cached_destination.has_value()) {
                const CoreCoord dram_core = device.virtual_core_from_logical_core(
                    device.logical_core_from_dram_channel(device.allocator_impl()->get_dram_channel_from_bank_id(bank)),
                    tt::CoreType::DRAM);
                cached_destination = BankDestination{
                    .noc_xy = device.get_noc_unicast_encoding(k_dispatch_downstream_noc, dram_core),
                    .base_address = device_buffer.page_address(bank, 0)};
            }
            const BankDestination& bank_destination = cached_destination.value();
            return {
                bank_destination.noc_xy,
                bank_destination.base_address + ((page / num_banks) * aligned_page_size) + (offset % page_size)};
        };

        // Writes device_patches[begin, end) as one fetch-queue entry.
        auto enqueue_patch_batch = [&](size_t begin, size_t end, uint32_t write_bytes, bool append_stall) {
            const uint32_t cmd_sequence_sizeB = write_bytes + (append_stall ? stall_size : 0);
            void* cmd_region = cq.issue_queue_reserve(cmd_sequence_sizeB);
            HugepageDeviceCommand command_sequence(metal_ctx, cmd_region, cmd_sequence_sizeB);
            for (size_t i = begin; i < end; ++i) {
                const MeshBufferPatch& patch = device_patches[i].get();
                const auto [noc_xy, address] = dram_destination_of_offset(patch.offset);
                command_sequence.add_dispatch_write_linear<true, true>(
                    0, noc_xy, address, patch.data.size() * sizeof(uint32_t), patch.data.data());
            }
            if (append_stall) {
                // The prefetcher reads ahead of the dispatcher, so without this stall a later replay could fetch the
                // command list before these writes land.
                command_sequence.add_dispatch_wait_with_prefetch_stall(CQ_DISPATCH_CMD_WAIT_FLAG_BARRIER, 0, 0, 0);
            }
            cq.publish(cmd_sequence_sizeB);
        };

        // Pack writes into batches no larger than max_command_size. The last batch also carries the stall.
        size_t batch_begin = 0;
        uint32_t batch_bytes = 0;
        for (size_t i = 0; i < device_patches.size(); ++i) {
            const uint32_t bytes = [&] {
                DeviceCommandCalculator calculator(metal_ctx);
                calculator.add_dispatch_write_linear<true, true>(
                    device_patches[i].get().data.size() * sizeof(uint32_t));
                return calculator.write_offset_bytes();
            }();
            const bool batch_has_writes = i > batch_begin;
            const bool write_overflows_batch = [&] {
                const bool is_last_patch = i == device_patches.size() - 1;
                const uint32_t required_stall_bytes = is_last_patch ? stall_size : 0;
                return batch_bytes + bytes + required_stall_bytes > max_command_size;
            }();
            if (batch_has_writes && write_overflows_batch) {
                enqueue_patch_batch(batch_begin, i, batch_bytes, /*append_stall=*/false);
                batch_begin = i;
                batch_bytes = 0;
            }
            batch_bytes += bytes;
        }
        enqueue_patch_batch(batch_begin, device_patches.size(), batch_bytes, /*append_stall=*/true);
    }
}

void FDMeshCommandQueue::drain_device_work() {
    auto lock = lock_api_function_();
    this->finish_nolock();
}

void FDMeshCommandQueue::submit_replay_buffer(
    const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& worker_descriptors,
    const std::vector<SubDeviceId>& sub_device_ids,
    const MeshBuffer& buffer) {
    const auto num_sub_devices = static_cast<uint32_t>(sub_device_ids.size());
    auto& sub_device_cq_owner = cq_shared_state_->sub_device_cq_owner;
    for (auto sub_device_id : sub_device_ids) {
        auto& sub_device = sub_device_cq_owner[*sub_device_id];
        sub_device.take_ownership(sub_device_id, this->id_);
    }

    auto cmd_sequence_sizeB =
        trace_dispatch::compute_trace_cmd_size(mesh_device_->impl().get_context_id(), num_sub_devices);

    trace_dispatch::TraceDispatchMetadata dispatch_md(
        cmd_sequence_sizeB,
        worker_descriptors,
        sub_device_ids,
        buffer.page_size(),
        buffer.num_pages(),
        buffer.address());

    for_each_device(
        *dispatch_thread_pool_,
        mesh_device_->impl().metal_env().get_rtoptions().get_workload_fan_out(),
        mesh_device_->impl().get_devices(),
        [&](Device& device) {
            trace_dispatch::issue_trace_commands(
                mesh_device_,
                host_cq(device, id_),
                dispatch_md,
                expected_num_workers_completed_,
                cq_shared_state_->worker_launch_message_buffer_state);
        });

    // The replayed exec buffer bypasses normal host cache tracking, so subsequent program enqueues must start from an
    // empty host-side view of the prefetcher cache.
    this->reset_prefetcher_cache_manager();

    trace_dispatch::update_worker_state_post_trace_execution(
        worker_descriptors,
        cq_shared_state_->worker_launch_message_buffer_state,
        config_buffer_mgr_,
        expected_num_workers_completed_);
}

void FDMeshCommandQueue::record_begin(const MeshTraceId& trace_id, const std::shared_ptr<MeshTraceDescriptor>& ctx) {
    auto lock = lock_api_function_();
    trace_id_ = trace_id;
    trace_ctx_ = ctx;
    cq_shared_state_->num_cqs_capturing_trace.fetch_add(1, std::memory_order_relaxed);

    swap(this->dummy_prefetcher_cache_manager_, this->prefetcher_cache_manager_);
}

void FDMeshCommandQueue::record_end() {
    MetalContext& metal_ctx = mesh_device_->impl().metal_context();
    const auto& hal = mesh_device_->impl().metal_env().get_hal();

    // At the beginning of the trace, expected_num_workers_completed is 0 on all devices on for each sub-device in the
    // trace. launch_msg_rd_ptr will also be 0 for all core-types used on each subdevice in the trace. At the end of the
    // trace, all devices should have the same values for those (for the core-types and sub-devices that were used in
    // the trace).  While executing the trace the devices may be out of sync, so we prepend dummy go messages to the
    // trace to ensure they are equal at the end.

    // Calculate device ranges that have an identical set of programs that run on them (including no programs at all).
    // Restrict to the local mesh partition so that multi-host traces only process locally-owned devices.
    auto local_mesh_range = mesh_device_->get_view().get_local_mesh_coord_range();
    std::vector<MeshCoordinateRange> device_ranges{local_mesh_range};
    for (auto& trace_node : trace_nodes_) {
        for (auto& [device_range, program] : trace_node.trace_nodes) {
            auto local_device_range = local_mesh_range.intersection(device_range);
            if (!local_device_range.has_value()) {
                continue;
            }
            partition_mesh_coordinate_ranges(device_ranges, *local_device_range);
        }
    }
    std::vector<uint32_t> exec_buf_end = {};

    DeviceCommand command_sequence(metal_ctx, hal.get_alignment(HalMemType::HOST));
    command_sequence.add_prefetch_exec_buf_end();

    exec_buf_end.reserve(command_sequence.size_bytes() / sizeof(uint32_t));
    for (int i = 0; i < command_sequence.size_bytes() / sizeof(uint32_t); i++) {
        exec_buf_end.push_back(static_cast<uint32_t*>(command_sequence.data())[i]);
    }
    size_t max_trace_size = 0;
    std::set<SubDeviceId> sub_device_ids;
    std::optional<std::unordered_map<SubDeviceId, TraceWorkerDescriptor>> overall_trace_worker_descriptors;
    for (const auto& range : device_ranges) {
        // NOTE: TraceNode objects may be shared across device ranges (when a program's device range
        // spans multiple partition ranges). Each iteration of this loop mutates
        // node.dispatch_metadata (sync_count, prefetcher_cache_info, etc.) on shared nodes. This is
        // safe because allocate_trace_programs() reinitializes dispatch_metadata at the start of
        // each range's processing, overwriting any stale mutations from a previous range.
        std::vector<TraceNode*> trace_nodes;
        trace_nodes.reserve(trace_nodes_.size());
        std::vector<MeshTraceNode*> mesh_trace_nodes;
        mesh_trace_nodes.reserve(trace_nodes_.size());
        // Per trace_nodes entry: the program's range and its per-device runtime args snapshot (or null).
        std::vector<std::pair<MeshCoordinateRange, const PerDeviceRuntimeArgs*>> node_per_device_runtime_args;
        node_per_device_runtime_args.reserve(trace_nodes_.size());
        std::vector<MeshTraceData::DevicePatch> device_patches;
        // Records the number of MeshTraceNodes that had no relevant program.
        struct UnusedNodeData {
            uint32_t unused_nodes_multicast = 0;
        };
        DispatchArray<UnusedNodeData> unused_nodes;

        for (auto& mesh_node : trace_nodes_) {
            bool used = false;
            for (size_t program_idx = 0; program_idx < mesh_node.trace_nodes.size(); ++program_idx) {
                auto& [device_range, node] = mesh_node.trace_nodes[program_idx];
                if (!device_range.intersects(range)) {
                    continue;
                }
                TT_ASSERT(range == *device_range.intersection(range));
                trace_nodes.push_back(&node);
                mesh_trace_nodes.push_back(&mesh_node);
                node_per_device_runtime_args.emplace_back(
                    device_range,
                    program_idx < mesh_node.per_device_runtime_args.size()
                        ? mesh_node.per_device_runtime_args[program_idx].get()
                        : nullptr);

                used = true;
                break;
            }
            if (!used) {
                auto& unused_node = unused_nodes[*mesh_node.sub_device_id];
                if (mesh_node.multicast_go_signals) {
                    unused_node.unused_nodes_multicast++;
                }
            }
        }
        std::vector<SimpleTraceAllocator::RingbufferConfig> ringbuffer_configs;
        ringbuffer_configs.reserve(hal.get_programmable_core_type_count());
        for (uint32_t idx = 0; idx < hal.get_programmable_core_type_count(); idx++) {
            auto core_type = hal.get_programmable_core_type(idx);
            uint32_t start = hal.get_dev_addr(core_type, tt::tt_metal::HalL1MemAddrType::KERNEL_CONFIG);
            uint32_t size;
            if (core_type == HalProgrammableCoreType::TENSIX) {
                size = mesh_device_->allocator_impl()->get_config().l1_unreserved_base - start;
            } else {
                size = hal.get_dev_size(core_type, tt::tt_metal::HalL1MemAddrType::KERNEL_CONFIG);
            }
            ringbuffer_configs.push_back({start, size});
        }
        SimpleTraceAllocator allocator{ringbuffer_configs};
        allocator.allocate_trace_programs(hal, trace_nodes);

        // Each device range produces an independent trace byte stream, so reset the prefetcher
        // cache manager to give each range a clean slate.
        this->reset_prefetcher_cache_manager();

        TraceCaptureBuffer trace_buffer;
        // The trace starts from launch message slot 0. The live state, shared by the mesh's CQs, is left alone.
        DispatchArray<LaunchMessageRingBufferState> worker_launch_message_buffer_state{};
        std::unordered_map<SubDeviceId, TraceWorkerDescriptor> trace_worker_descriptors;
        // Output a GO signal for each unused mesh node, to ensure that the launch message buffer write pointer and
        // number of expected workers matches across all devices. We do this at the beginning of the trace, becaue the
        // last program in the trace may continue running after the trace ends, so we can't do adjustments after it.
        // TODO: Use a single command to update the expected number of workers, rather than repeated commands.
        for (uint32_t sub_device_id = 0; sub_device_id < mesh_device_->num_sub_devices(); sub_device_id++) {
            for (uint32_t i = 0; i < unused_nodes[sub_device_id].unused_nodes_multicast; i++) {
                SubDeviceId sub_device{static_cast<uint8_t>(sub_device_id)};
                auto& trace_worker_descriptor = trace_worker_descriptors[sub_device];
                auto& worker_launch_msg_state = worker_launch_message_buffer_state[sub_device_id];
                program_dispatch::ProgramDispatchMetadata go_signal_md;
                go_signal_md.prefetcher_cache_info.is_cached = true;
                write_go_signal_sequence(
                    trace_buffer,
                    this->mesh_device_,
                    sub_device,
                    trace_worker_descriptor.num_completion_worker_cores,
                    /*send_mcast=*/true,
                    worker_launch_msg_state.get_mcast_wptr(),
                    go_signal_md,
                    std::nullopt);

                trace_worker_descriptor.num_completion_worker_cores +=
                    mesh_device_->num_worker_cores(HalProgrammableCoreType::TENSIX, sub_device);
                worker_launch_msg_state.inc_mcast_wptr(1);
                trace_worker_descriptor.num_traced_programs_needing_go_signal_multicast++;
            }
        }
        DispatchArray<uint32_t> starting_workers_completed{};
        // SimpleTraceAllocator assumes the sync starts at 0, so keep track of the number of allocations to add.
        for (auto& [sub_device_id, trace_worker_descriptor] : trace_worker_descriptors) {
            starting_workers_completed[*sub_device_id] = trace_worker_descriptor.num_completion_worker_cores;
        }

        for (uint32_t node_idx = 0; node_idx < trace_nodes.size(); node_idx++) {
            auto& node = *trace_nodes[node_idx];
            auto sub_device_id = node.sub_device_id;
            auto& program = *node.program;
            auto& mesh_node = *mesh_trace_nodes[node_idx];

            sub_device_ids.insert(sub_device_id);

            // Snapshot of expected workers from previous programs, used for dispatch_wait cmd generation.
            // Compute the total number of workers this program uses
            uint32_t num_workers = node.num_workers;

            // Access the program dispatch-command cache
            uint64_t command_hash = *mesh_device_->get_active_sub_device_manager_id();
            auto& cached_program_command_sequence =
                program.get_trace_cached_program_command_sequences().at(command_hash);

            // Set up prefetcher cache info for this program. The prefetcher cache is a ring buffer
            // in the prefetcher's SRAM; it caches kernel binaries read from device DRAM to avoid
            // repeated DRAM reads on re-execution. Skip if the binary is already resident in the
            // worker SRAM ring buffer (send_binary == false) — no DRAM read will happen at all.
            // For programs whose binary fits in the cache, query its position in the SRAM ring
            // buffer. For programs that don't fit (binary too large), reset the cache so that later
            // programs can gradually reload it.
            if (node.dispatch_metadata.send_binary && cached_program_command_sequence.prefetcher_cache_used) {
                auto cache_result = prefetcher_cache_manager_->get_cache_offset(
                    program.get_id(), cached_program_command_sequence.kernel_bins_sizeB);
                TT_ASSERT(
                    cache_result.has_value(),
                    "Prefetcher cache query failed for program {} with size {} in trace recording",
                    program.get_id(),
                    cached_program_command_sequence.kernel_bins_sizeB);
                node.dispatch_metadata.prefetcher_cache_info = {
                    .mesh_max_program_kernels_sizeB = cached_program_command_sequence.kernel_bins_sizeB,
                    .is_cached = cache_result->is_cached,
                    .offset = cache_result->offset * prefetcher_dram_aligned_block_size_};
            } else if (node.dispatch_metadata.send_binary) {
                // Binary too large for the prefetcher cache. Reset the cache so that later
                // programs can reload it from scratch.
                this->reset_prefetcher_cache_manager();
            }

            auto& worker_launch_msg_state = worker_launch_message_buffer_state[*sub_device_id];

            // The allocator computed sync_count relative to 0, but dummy GO signals prepended to
            // this device range's trace stream contribute starting_workers_completed to the
            // dispatch completion counter. Offset sync_count before it is patched into the stall
            // command by update_traced_program_dispatch_commands.
            node.dispatch_metadata.sync_count += starting_workers_completed[*sub_device_id];

            // Update the generated dispatch commands based on the state of the CQ and the ring buffer
            program_dispatch::update_traced_program_dispatch_commands(
                node,
                cached_program_command_sequence,
                worker_launch_msg_state.get_mcast_wptr(),
                trace_worker_descriptors[sub_device_id].num_completion_worker_cores,
                ProgramBinaryStatus::Committed);

            const SubDeviceRecorder trace_sub_device_recorder(mesh_device_, sub_device_id);
            if (trace_sub_device_recorder.enabled()) {
                for_each_local(mesh_device_, range, [&](const MeshCoordinate& coord) {
                    trace_sub_device_recorder.record(
                        mesh_device_->impl().get_device(coord)->id(), node.program_runtime_id, sub_device_id);
                });
            }

            // Issue dispatch commands for this program
            const auto& [program_range, per_device_runtime_args] = node_per_device_runtime_args[node_idx];
            if (per_device_runtime_args == nullptr) {
                program_dispatch::write_program_command_sequence(
                    cached_program_command_sequence,
                    trace_buffer,
                    node.dispatch_metadata.stall_first,
                    node.dispatch_metadata.stall_before_program,
                    node.dispatch_metadata.send_binary);
            } else {
                // The stream carries the program's own words; record where each field landed in it, and the
                // value of every local device of this partition that has one, to patch per device when the trace
                // is written to the devices.
                const auto resolved =
                    resolve_per_device_runtime_args(*per_device_runtime_args, cached_program_command_sequence);
                std::vector<RtaPatch> default_patches;
                default_patches.reserve(resolved.size());
                for (const auto& [location, field] : resolved) {
                    default_patches.push_back({location, location, field->num_words});
                }
                std::vector<uint32_t> stream_offsets;
                program_dispatch::write_program_command_sequence(
                    cached_program_command_sequence,
                    trace_buffer,
                    node.dispatch_metadata.stall_first,
                    node.dispatch_metadata.stall_before_program,
                    node.dispatch_metadata.send_binary,
                    default_patches,
                    &stream_offsets);
                for_each_local(mesh_device_, range, [&](const MeshCoordinate& coord) {
                    const uint32_t coord_index = coordinate_index_in_range(program_range, coord);
                    for (size_t i = 0; i < resolved.size(); ++i) {
                        const auto* field = resolved[i].field;
                        if (field->present[coord_index] == 0) {
                            continue;
                        }
                        const auto* value = field->values.data() + static_cast<size_t>(coord_index) * field->num_words;
                        device_patches.push_back(MeshTraceData::DevicePatch{
                            coord, stream_offsets[i], std::vector<uint32_t>(value, value + field->num_words)});
                    }
                });
            }

            // Update wptrs for tensix launch message in the device class
            if (mesh_node.multicast_go_signals) {
                worker_launch_msg_state.inc_mcast_wptr(1);
                trace_worker_descriptors[sub_device_id].num_traced_programs_needing_go_signal_multicast++;
            }
            trace_worker_descriptors[sub_device_id].num_completion_worker_cores += num_workers;
        }

        std::vector<uint32_t> trace_data = std::move(trace_buffer).take();
        trace_data.insert(trace_data.end(), exec_buf_end.begin(), exec_buf_end.end());

        max_trace_size = std::max(max_trace_size, trace_data.size());

        trace_ctx_->ordered_trace_data.push_back(
            MeshTraceData{range, std::move(trace_data), std::move(device_patches)});

        if (!overall_trace_worker_descriptors) {
            overall_trace_worker_descriptors = trace_worker_descriptors;
        } else {
            TT_FATAL(
                overall_trace_worker_descriptors == trace_worker_descriptors,
                "All device ranges must produce identical TraceWorkerDescriptors after dummy GO equalization");
        }
    }
    trace_ctx_->total_trace_size = max_trace_size * sizeof(uint32_t);

    trace_ctx_->sub_device_ids.reserve(sub_device_ids.size());
    if (overall_trace_worker_descriptors) {
        trace_ctx_->descriptors = overall_trace_worker_descriptors.value();
    }

    for (auto& [sub_device_id, trace_worker_descriptor] : trace_ctx_->descriptors) {
        trace_ctx_->sub_device_ids.push_back(sub_device_id);
    }

    trace_ctx_->ephemeral_l1_footprints.deduplicate();

    trace_nodes_.clear();

    trace_id_ = std::nullopt;
    trace_ctx_ = nullptr;
    cq_shared_state_->num_cqs_capturing_trace.fetch_sub(1, std::memory_order_relaxed);

    // Trace has modified the prefetcher cache manager so reset it first and then swap to restore the state as before
    // the recording
    this->reset_prefetcher_cache_manager();
    swap(this->dummy_prefetcher_cache_manager_, this->prefetcher_cache_manager_);
}

bool FDMeshCommandQueue::any_cq_capturing_trace() const {
    return cq_shared_state_->num_cqs_capturing_trace.load(std::memory_order_relaxed) != 0;
}

std::pair<bool, size_t> FDMeshCommandQueue::query_prefetcher_cache(uint64_t workload_id, uint32_t lengthB) {
    auto result = prefetcher_cache_manager_->get_cache_offset(workload_id, lengthB);
    TT_FATAL(
        result.has_value(),
        "Prefetcher cache query failed. Cache size: {}, requested: {}",
        this->prefetcher_cache_manager_->get_cache_sizeB(),
        lengthB);
    return std::make_pair(result.value().is_cached, result.value().offset * this->prefetcher_dram_aligned_block_size_);
}

void FDMeshCommandQueue::reset_prefetcher_cache_manager() { prefetcher_cache_manager_->reset(); }

void FDMeshCommandQueue::invalidate_prefetcher_cache_after_pinned_write() { this->reset_prefetcher_cache_manager(); }

// Reading from device would clobber prefetcher cache
void FDMeshCommandQueue::prepare_shard_reads() { this->reset_prefetcher_cache_manager(); }

int FDMeshCommandQueue::get_prefetcher_cache_sizeB() const {
    return this->prefetcher_cache_manager_->get_cache_sizeB();
}

void FDMeshCommandQueue::wait_for_completion(bool reset_launch_msg_state) {
    if (in_use_) {
        size_t num_sub_devices = mesh_device_->num_sub_devices();
        TT_FATAL(!any_cq_capturing_trace(), "Cannot reset worker state during trace capture");
        cq_shared_state_->sub_device_cq_owner.clear();
        cq_shared_state_->sub_device_cq_owner.resize(num_sub_devices);
        for (auto* device : mesh_device_->impl().get_devices()) {
            program_dispatch::reset_worker_dispatch_state_on_device(
                mesh_device_,
                host_cq(*device, id_),
                expected_num_workers_completed_,
                cq_shared_state_->worker_launch_message_buffer_state,
                reset_launch_msg_state,
                /*setup_commands=*/{});
        }
        program_dispatch::reset_config_buf_mgrs_and_expected_workers(
            mesh_device_->impl().metal_env().get_hal(),
            config_buffer_mgr_,
            expected_num_workers_completed_,
            mesh_device_->num_sub_devices(),
            mesh_device_->allocator_impl()->get_config().l1_unreserved_base);
        if (reset_launch_msg_state) {
            std::for_each(
                this->cq_shared_state_->worker_launch_message_buffer_state.begin(),
                this->cq_shared_state_->worker_launch_message_buffer_state.begin() + num_sub_devices,
                std::mem_fn(&LaunchMessageRingBufferState::reset));
        }
        finish();
    }
}

void FDMeshCommandQueue::finish_and_reset_in_use() {
    if (in_use_) {
        auto lock = lock_api_function_();
        const uint32_t current_event = last_event_id_;
        for (auto* device : mesh_device_->impl().get_devices()) {
            TT_ASSERT(
                host_cq(*device, id_).last_completed_event() == current_event,
                "Current event must be equal to last completed event");
            host_cq(*device, id_).reset_events(UINT32_MAX);
        }
        // The next event ID is 0.
        last_event_id_ = UINT32_MAX;
        finish_nolock({});

        in_use_ = false;
    }
}

}  // namespace tt::tt_metal::distributed
