// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/buffers/buffer_impl.hpp"
#include <tt_stl/fmt.hpp>
#include <algorithm>
#include <iterator>
#include <mutex>
#include "sd_mesh_command_queue.hpp"
#include "mesh_event_impl.hpp"
#include "impl/profiler/tt_metal_profiler.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/dispatch/host_device_transfer.hpp"
#include "tt_metal/impl/threading/thread_pool.hpp"
#include "tt_metal/impl/program/program_impl.hpp"
#include "tt_metal/impl/program/slow_dispatch.hpp"
#include "tt_metal/impl/kernels/kernel.hpp"
#include "mesh_workload_impl.hpp"
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include <tt-metalium/experimental/core_subset_write/buffer_write.hpp>
#include <tt-metalium/experimental/dispatch_context.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#ifdef TT_METAL_USE_EMULE
#include "emule_deferred_mesh_dispatch.hpp"
#include "emulated_program_runner.hpp"  // emule mesh register/run split
#endif
#include <array>
#include <cstring>
#include <memory>
#include <utility>
#include <unordered_set>
#include <llrt/tt_cluster.hpp>
#include <llrt/llrt.hpp>
#include "impl/profiler/host_capture.hpp"
#include <distributed/mesh_device_impl.hpp>
#ifdef TT_METAL_USE_EMULE
#include <thread>
#endif

namespace {

// Slow dispatch DMAs each device's shards straight out of the pinned buffer, so its pin pays off per device rather than
// per upload. Below this many bytes for one device, the bounce-buffer copy was as fast or faster on Blackhole.
constexpr size_t k_pin_write_min_bytes_per_device = 8 * 1024 * 1024;  // 8 MB

bool logical_cores_intersect(
    const std::vector<std::vector<tt::tt_metal::CoreCoord>>& previous_cores,
    const std::vector<std::vector<tt::tt_metal::CoreCoord>>& current_cores) {
    // The outer index is the programmable_core_type (TENSIX, DRAM, ETH, ...). Two CoreCoords
    // with the same (x, y) but different programmable core types refer to physically distinct
    // cores (e.g., DRAM (0,0) is bank 0; WORKER (0,0) is the bottom-left compute core), so we
    // must only consider intersection WITHIN the same programmable core type.
    const size_t shared = std::min(previous_cores.size(), current_cores.size());
    for (size_t pct = 0; pct < shared; ++pct) {
        const auto& prev_group = previous_cores[pct];
        const auto& curr_group = current_cores[pct];
        if (prev_group.empty() || curr_group.empty()) {
            continue;
        }
        std::unordered_set<tt::tt_metal::CoreCoord> previous_cores_set(prev_group.begin(), prev_group.end());
        for (const auto& core : curr_group) {
            if (previous_cores_set.contains(core)) {
                return true;
            }
        }
    }
    return false;
}

#ifdef TT_METAL_USE_EMULE
// Drive this mesh's parked run to completion. FENCE POINTS ONLY: draining a FEED path wedges it.
void drain_emule_run(tt::tt_metal::distributed::MeshDevice* mesh_device, tt::TargetDevice target, const void* queue) {
    if (target != tt::TargetDevice::Emule) {
        return;
    }
    tt::tt_metal::emule::flush_deferred_mesh_dispatch();
    std::vector<int> device_ids;
    device_ids.reserve(mesh_device->impl().get_devices().size());
    for (auto device_id : mesh_device->get_device_ids()) {
        device_ids.push_back(static_cast<int>(device_id));
    }
    tt::tt_metal::emule::drain_device(device_ids, queue);
}
#else
void drain_emule_run(tt::tt_metal::distributed::MeshDevice*, tt::TargetDevice, const void*) {}
#endif

}  // namespace

namespace tt::tt_metal::distributed {

SDMeshCommandQueue::SDMeshCommandQueue(
    MeshDevice* mesh_device,
    uint32_t id,
    std::shared_ptr<ThreadPool> dispatch_thread_pool,
    std::function<std::lock_guard<std::mutex>()> lock_api_function,
    std::shared_ptr<distributed::multihost::DistributedContext> distributed_context) :
    MeshCommandQueueBase(mesh_device, id, std::move(dispatch_thread_pool), std::move(lock_api_function)),
    active_distributed_context_(std::move(distributed_context)) {
    // Init thread pool with all local devices for parallel dispatch.
    // One thread per device enables NUMA-aware CPU binding.
    auto local_devices = mesh_device_->impl().get_devices();
    if (local_devices.size() > 1) {
        launch_thread_pool_ = create_device_bound_thread_pool(mesh_device_->impl().get_context_id(), local_devices);
    }
}

SDMeshCommandQueue::~SDMeshCommandQueue() {
    // Drain workloads enqueued non-blocking before the queue goes away, matching FDMeshCommandQueue's
    // destructor. Otherwise a program still running at device close is killed mid-flight by the core
    // reset on the next open, and the Tensix state it leaves behind can hang or corrupt the next
    // program on the same cores.
    if (this->get_target_device_type() == tt::TargetDevice::Mock) {
        return;
    }
    try {
        wait_for_cores_idle();
    } catch (const std::exception& e) {
        // Destructors must not throw; leave the cores as they are and report it.
        log_warning(tt::LogMetal, "SDMeshCommandQueue destructor: failed waiting for in-flight programs: {}", e.what());
    }
}

std::optional<MeshTraceId> SDMeshCommandQueue::trace_id() const {
    // Slow dispatch never records traces, so no trace is ever in progress. Return nullopt
    // ("not recording") rather than throwing, so callers can query trace state unconditionally
    // (e.g. QueueTensorPrefetcherRequest deciding capture-vs-send) under slow dispatch.
    return std::nullopt;
}

bool SDMeshCommandQueue::should_pin_write(
    const MeshBuffer& buffer, size_t /*local_bytes*/, size_t max_shard_bytes) const {
    // Each device's write threads DMA their own shard, so the pin is worth it when one shard is big enough.
    if (max_shard_bytes < k_pin_write_min_bytes_per_device) {
        return false;
    }
    // Only DMA reads the pin, and an interleaved buffer is written one page at a time, so its pages must reach the
    // DMA minimum. A sharded buffer is written one contiguous shard per core.
    if (is_sharded(buffer.device_local_config().sharding_args.buffer_layout())) {
        return true;
    }
    const auto& hal = mesh_device_->impl().metal_env().get_hal();
    return buffer.page_size() >= hal.get_dma_write_min_bytes(tt::umd::IoOrdering::Relaxed);
}

bool SDMeshCommandQueue::write_shard_to_device(
    const MeshBuffer& buffer,
    const MeshCoordinate& device_coord,
    const void* src,
    const std::optional<BufferRegion>& region,
    ttsl::Span<const SubDeviceId> sub_device_ids,
    std::shared_ptr<experimental::PinnedMemory> pinned_memory,
    const tt::tt_metal::CoreRangeSet* logical_core_filter,
    uint64_t host_page_stride) {
    if (!mesh_device_->impl().is_local(device_coord)) {
        return false;
    }
    if (this->get_target_device_type() == tt::TargetDevice::Mock) {
        return false;  // Skip hardware write for mock devices
    }
    // Wait for idle here to ensure that a previous program potentially using this address space
    // is complete.
    wait_for_cores_idle();

    auto* device_buffer = buffer.get_device_buffer(device_coord);
    auto region_value = region.value_or(BufferRegion(0, device_buffer->size()));
    auto shard_view = device_buffer->impl().view(*device_buffer, region_value);

    TT_FATAL(sub_device_ids.empty(), "Sub-device IDs are not supported for slow dispatch");
    if (tt::tt_metal::GraphTracker::instance().hook_write_to_device(&buffer)) {
        return false;
    }

    const auto* host_data = static_cast<const uint8_t*>(src);
    std::unique_ptr<uint8_t[]> packed_pages;
    if (host_page_stride != 0) {
        const uint64_t page_size = shard_view->page_size();
        packed_pages = std::make_unique_for_overwrite<uint8_t[]>(region_value.size);
        for (uint64_t page = 0; page < shard_view->num_pages(); page++) {
            std::memcpy(packed_pages.get() + (page * page_size), host_data + (page * host_page_stride), page_size);
        }
        host_data = packed_pages.get();
    }
    auto payload = ttsl::Span<const uint8_t>(host_data, region_value.size);
    // Timed per shard, after wait_for_cores_idle(), so the time is the transfer alone.
    ScopedHostTransfer transfer_stats(
        host_transfer_stats_,
        HostTransferCategory::BufferWriteSlowDispatch,
        host_transfer_stats_->enabled() ? host_bytes_written(*shard_view, region_value.size, logical_core_filter) : 0);
    const ChipId chip_id = device_buffer->device()->id();
    if (logical_core_filter != nullptr) {
        tt::tt_metal::experimental::core_subset_write::WriteToBuffer(*shard_view, payload, *logical_core_filter);
    } else if (pinned_memory != nullptr && pinned_memory->has_device(chip_id)) {
        tt::tt_metal::slow_dispatch::WriteToBuffer(*shard_view, payload, pinned_memory->get_buffer(chip_id));
    } else {
        tt::tt_metal::slow_dispatch::WriteToBuffer(*shard_view, payload);
    }
    // Pinned or not, the write has finished reading host memory when it returns, so there is no pinned memory for the
    // caller to keep alive past this call.
    return false;
}

void SDMeshCommandQueue::read_shard_from_device(
    const MeshBuffer& buffer,
    const MeshCoordinate& device_coord,
    void* dst,
    std::shared_ptr<experimental::PinnedMemory> /* pinned_memory */,
    const std::optional<BufferRegion>& region,
    std::unordered_map<IDevice*, uint32_t>&,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    if (!mesh_device_->impl().is_local(device_coord)) {
        return;
    }
    if (this->get_target_device_type() == tt::TargetDevice::Mock) {
        return;  // Skip hardware read for mock devices
    }
    auto* device_buffer = buffer.get_device_buffer(device_coord);
    auto shard_view =
        device_buffer->impl().view(*device_buffer, region.value_or(BufferRegion(0, device_buffer->size())));

    TT_FATAL(sub_device_ids.empty(), "Sub-device IDs are not supported for slow dispatch");
    if (tt::tt_metal::GraphTracker::instance().hook_read_from_device(&buffer)) {
        return;
    }

    ScopedHostTransfer transfer_stats(
        host_transfer_stats_, HostTransferCategory::BufferReadSlowDispatch, shard_view->size());
    tt::tt_metal::slow_dispatch::ReadFromBuffer(*shard_view, static_cast<uint8_t*>(dst));
}

void SDMeshCommandQueue::prepare_shard_reads() {
    if (this->get_target_device_type() == tt::TargetDevice::Mock) {
        return;
    }
    // Wait for idle so the programs emitting this data are complete; under emule the drain is what does it.
    drain_emule_run(mesh_device_, get_target_device_type(), this);
    wait_for_cores_idle();
}

void SDMeshCommandQueue::submit_memcpy_request(
    std::unordered_map<IDevice*, uint32_t>& /*num_txns_per_device*/,
    bool /*blocking*/,
    std::vector<MemoryPin> /*memory_pins*/) {}

WorkerConfigBufferMgr& SDMeshCommandQueue::get_config_buffer_mgr(uint32_t /*index*/) {
    TT_THROW("Not supported for slow dispatch");
}

void SDMeshCommandQueue::wait_for_cores_idle() {
    // Shard writes run on one dispatch thread per device and each starts here. The first to take the
    // lock waits on every device and clears the map; the rest find it empty.
    std::lock_guard<std::mutex> guard(logical_cores_mutex_);
    auto& context = mesh_device_->impl().metal_context();
    if (!programs_in_flight_.empty()) {
        // Emulated devices keep this map empty (see enqueue_mesh_workload): tt-emule, not this wait, orders
        // later work after a run, so this block is a no-op for them.
        for (const auto& [device_id, programs] : programs_in_flight_) {
            for (const auto& logical_cores : programs) {
                tt::llrt::internal_::wait_for_idle(context, device_id, logical_cores);
            }
        }
        // Windows close after the last wait, so one device's closing reads do not run while another device still works.
        for (const auto& [device_id, programs] : programs_in_flight_) {
            tt::tt_metal::host_capture::end_pending(context, device_id);
        }
        programs_in_flight_.clear();
    }
#ifdef TT_METAL_USE_EMULE
    // A deferred emulated dispatch leaves the map empty without having run its programs.
    if (tt::tt_metal::emule::deferred_mesh_dispatch_has_queue(this)) {
        return;
    }
#endif
    num_workloads_idle_ = num_workloads_enqueued_.load();
}

bool SDMeshCommandQueue::event_completed(const MeshEvent& event) {
    // Slow dispatch records no event; the id says how many workloads this queue had enqueued.
    return event.impl().id() <= num_workloads_idle_;
}

void SDMeshCommandQueue::dispatch_program(
    const MeshCoordinateRange& coord_range,
    Program& program,
    bool blocking,
    const PerDeviceRuntimeArgs* per_device_runtime_args,
    const experimental::KernelConfigBufferImpl* kernel_config_buffer) {
    auto& context = mesh_device_->impl().metal_context();
    const auto& program_cores = program.impl().logical_cores();

    // Collect local devices for this program, handling async idle checks
    std::vector<IDevice*> local_devices;
    std::vector<uint32_t> local_coord_indices;  // coordinate index in coord_range, per local device
    local_devices.reserve(coord_range.shape().mesh_size());
    for (const auto& coord : coord_range) {
        if (!mesh_device_->impl().is_local(coord)) {
            continue;
        }
        local_coord_indices.push_back(coordinate_index_in_range(coord_range, coord));
        auto* device = mesh_device_->impl().get_device(coord);
        const ChipId device_id = device->id();
        std::vector<ProgramCores> programs_to_wait;
        bool others_in_flight = false;
        {
            std::lock_guard<std::mutex> guard(logical_cores_mutex_);
            if (asynchronous_slow_dispatch_enabled_) {
                auto it = programs_in_flight_.find(device_id);
                if (it != programs_in_flight_.end()) {
                    // Wait for every core of the programs this one overlaps, since it may read what they write, but not
                    // for the others: a long-running program may itself be waiting for this launch. The wait happens
                    // after exiting the critical section.
                    auto& programs = it->second;
                    const auto overlapping =
                        std::stable_partition(programs.begin(), programs.end(), [&](const ProgramCores& cores) {
                            return !logical_cores_intersect(cores, program_cores);
                        });
                    programs_to_wait.assign(
                        std::make_move_iterator(overlapping), std::make_move_iterator(programs.end()));
                    programs.erase(overlapping, programs.end());
                    others_in_flight = !programs.empty();
                }
            }
        }

        if (!programs_to_wait.empty()) {
            for (const auto& cores : programs_to_wait) {
                tt::llrt::internal_::wait_for_idle(context, device_id, cores);
            }
            // With another program still running, begin_program closes the open window as overlapped instead.
            if (!others_in_flight) {
                tt::tt_metal::host_capture::end_pending(context, device_id);
            }
        }

        local_devices.push_back(device);
    }

    if (local_devices.empty()) {
        return;
    }

    // Per-device runtime args: slow dispatch writes each device's runtime args from the kernel's own storage, so each
    // device's field values are written there before it is dispatched, and the program's own values are restored
    // after the last one.
    struct FieldWords {
        uint32_t* words;
        const PerDeviceRuntimeArgsField* field;
        std::vector<uint32_t> defaults;
    };
    std::vector<FieldWords> per_device_fields;
    if (per_device_runtime_args != nullptr) {
        for (const auto& field : per_device_runtime_args->fields) {
            const auto kernel = program.impl().get_kernel(field->kernel);
            uint32_t* words = (field->core.has_value() ? kernel->runtime_args_data(*field->core).data()
                                                       : kernel->common_runtime_args_data().data()) +
                              field->first_word;
            per_device_fields.push_back({words, field.get(), std::vector<uint32_t>(words, words + field->num_words)});
        }
    }
    auto apply_per_device_args = [&](size_t local_index) {
        for (auto& [words, field, defaults] : per_device_fields) {
            const uint32_t coord_index = local_coord_indices[local_index];
            const uint32_t* src = field->present[coord_index] != 0
                                      ? field->values.data() + static_cast<size_t>(coord_index) * field->num_words
                                      : defaults.data();
            std::copy(src, src + field->num_words, words);
        }
    };
    // Restores the program's own values when this scope ends, including on an exception from dispatch.
    struct RestorePerDeviceArgs {
        std::vector<FieldWords>& fields;
        ~RestorePerDeviceArgs() {
            for (auto& [words, field, defaults] : fields) {
                std::copy(defaults.begin(), defaults.end(), words);
            }
        }
    } restore_per_device_args{per_device_fields};

    // Emule note: the register/run split is bracketed by enqueue_mesh_workload around the whole
    // workload, not here per-program, so cross-chip sender/receiver programs co-run in one scheduler
    // generation. LaunchProgram / DispatchCompiledProgramToDevice below only register (defer flag set
    // by the outer begin_mesh_dispatch).

    if (configure_only_) {
        log_warning(tt::LogMetal, "DISPATCH_PROGRAM cfg_only={}", configure_only_);
        // Configure every device and stop: no go signal, nothing runs, nothing to wait for. These
        // cores are not registered as busy, so a later dispatch does not wait on them.
        for (size_t i = 0; i < local_devices.size(); i++) {
            apply_per_device_args(i);
            tt_metal::slow_dispatch::ConfigureProgramWithoutLaunch(local_devices[i], program, kernel_config_buffer);
        }
        return;
    }

    if (tt_metal::host_capture::enabled(context.rtoptions())) {
        // A host capture opens its window of every device between the writes that prepare the devices and the go
        // signals, so a device's snapshot never runs while an earlier device already works and no device starts later
        // than another by a snapshot.
        tt_metal::slow_dispatch::PrepareProgram(*local_devices[0], program);
        std::vector<bool> staged;
        for (size_t i = 0; i < local_devices.size(); i++) {
            apply_per_device_args(i);
            staged.push_back(
                tt_metal::slow_dispatch::StageCompiledProgram(local_devices[i], program, kernel_config_buffer));
        }
        tt_metal::host_capture::begin_programs(context, local_devices, program);
        for (size_t i = 0; i < local_devices.size(); i++) {
            if (staged[i]) {
                tt_metal::slow_dispatch::SendCompiledProgramGo(local_devices[i], program, kernel_config_buffer);
            }
        }
    } else {
        // First device: full launch (compiles, finalizes, allocates CBs, dispatches)
        apply_per_device_args(0);
        tt_metal::slow_dispatch::LaunchProgramAsync(
            *local_devices[0], program, /*force_slow_dispatch=*/false, kernel_config_buffer);

        // Remaining devices: dispatch pre-compiled binary only.
        // TODO: This loop can be parallelized with a inner thread loop
        // since 1 program can span multiple devices on different PCIe links.
        // For 1:1 program-to-device mapping, this loop is empty.
        for (size_t i = 1; i < local_devices.size(); i++) {
            apply_per_device_args(i);
            tt_metal::slow_dispatch::DispatchCompiledProgram(local_devices[i], program, kernel_config_buffer);
        }
    }

    if (blocking) {
        // Can be parallelized: wait across all devices
        for (auto* device : local_devices) {
            tt::llrt::internal_::wait_for_idle(context, device->id(), program_cores);
        }
        for (auto* device : local_devices) {
            bool others_in_flight = false;
            {
                std::lock_guard<std::mutex> guard(logical_cores_mutex_);
                const auto it = programs_in_flight_.find(device->id());
                others_in_flight = asynchronous_slow_dispatch_enabled_ && it != programs_in_flight_.end() &&
                                   !it->second.empty();
            }
            // With another program still running the window stays open, so that the next launch is marked as overlapped.
            if (!others_in_flight) {
                tt_metal::host_capture::program_done(context, device->id(), program);
            }
            tt_metal::detail::ReadDeviceProfilerResults(device);
        }
    } else {
        {
            std::lock_guard<std::mutex> guard(logical_cores_mutex_);
            for (auto* device : local_devices) {
                auto& programs = programs_in_flight_[device->id()];
                if (!asynchronous_slow_dispatch_enabled_) {
                    programs.clear();
                }
                programs.push_back(program_cores);
            }
        }
    }
}

void SDMeshCommandQueue::enqueue_mesh_workload(MeshWorkload& mesh_workload, bool blocking) {
    enqueue_mesh_workload_impl(mesh_workload, blocking, /*kernel_config_buffer=*/nullptr);
}

void SDMeshCommandQueue::enqueue_mesh_workload(
    MeshWorkload& mesh_workload, const experimental::KernelConfigBufferImpl& kernel_config_buffer, bool blocking) {
    enqueue_mesh_workload_impl(mesh_workload, blocking, &kernel_config_buffer);
}

void SDMeshCommandQueue::enqueue_mesh_workload_impl(
    MeshWorkload& mesh_workload, bool blocking, const experimental::KernelConfigBufferImpl* kernel_config_buffer) {
    if (this->get_target_device_type() == tt::TargetDevice::Mock) {
        // Skip workload execution for mock devices. They run nothing, so no workload held for this queue still runs.
        ReleasedWorkloads released;
        auto lock = lock_api_function_();
        this->take_held_workloads_nolock(released);
        return;
    }

    auto lock = lock_api_function_();

    // Recorded before the wait below, which then confirms the held workloads have finished.
    this->record_held_completions_nolock(SubDeviceId{0});
    if (!asynchronous_slow_dispatch_enabled_) {
        wait_for_cores_idle();
    }
    num_workloads_enqueued_++;

    auto& range_program_map = mesh_workload.get_programs();
    auto per_device_runtime_args_of = [&](const MeshCoordinateRange& coord_range) -> const PerDeviceRuntimeArgs* {
        return mesh_workload.impl().has_per_device_runtime_args()
                   ? mesh_workload.impl().per_device_runtime_args(coord_range)
                   : nullptr;
    };

#ifdef TT_METAL_USE_EMULE
    if (this->get_target_device_type() == tt::TargetDevice::Emule) {
        // Co-schedule every program in this workload in one fiber run so cross-chip sender/receiver
        // programs co-run in one scheduler generation and the teleport's fiber wake reaches the
        // parked receiver. Register all (deferred) sequentially (not the thread pool, to avoid a
        // fiber-registration race), then run once.
        // Excludes the socket feeders' pump_device(): a dispatch onto a parked run resumes it.
        bool already_registered = false;
        if (tt::tt_metal::emule::deferred_mesh_dispatch_enabled() && !blocking) {
            already_registered = tt::tt_metal::emule::deferred_mesh_dispatch_has_queue(this);
        }
        if (already_registered) {
            // This queue already registered into the pending generation; running it now keeps that
            // registration's core state intact (see emule_pending_queues).
            tt::tt_metal::emule::flush_deferred_mesh_dispatch();
        }
        TT_FATAL(
            !mesh_workload.impl().has_per_device_runtime_args(),
            "Per-device runtime args are not supported on emulated devices");
        tt::tt_metal::emule::MeshDispatchLock dispatch_lock;
        tt::tt_metal::emule::begin_mesh_dispatch();
        for (auto& [coord_range, program] : range_program_map) {
            // Register only (defer).
            dispatch_program(
                coord_range, program, /*blocking=*/false, /*per_device_runtime_args=*/nullptr, kernel_config_buffer);
        }
        if (tt::tt_metal::emule::deferred_mesh_dispatch_enabled() && !blocking) {
            // Leave the programs registered so a peer queue's workload can join this generation;
            // the run happens at the next fence (see emule_flush_deferred). A blocking enqueue must
            // still run here — its caller is entitled to assume the work completed on return.
            tt::tt_metal::emule::register_deferred_mesh_dispatch_queue(this);
            std::lock_guard<std::mutex> guard(logical_cores_mutex_);
            programs_in_flight_.clear();
            return;
        }
        tt::tt_metal::emule::run_mesh_dispatch(this, blocking);  // one concurrent run across all programs/chips
        // A blocking run has completed every program. A non-blocking one may still be running; tt-emule drives it
        // at the next dispatch onto it or at Finish (drain_device), so the silicon idle wait does not apply either
        // way: keep the "previous workload cores" map empty (the emule invariant wait_for_cores_idle relies on).
        {
            std::lock_guard<std::mutex> guard(logical_cores_mutex_);
            programs_in_flight_.clear();
        }
        return;
    }
#endif

    if (launch_thread_pool_) {
        // Dispatch programs in parallel
        for (auto& [coord_range, program] : range_program_map) {
            // Find first local device for thread binding
            IDevice* device = nullptr;
            for (const auto& coord : coord_range) {
                if (mesh_device_->impl().is_local(coord)) {
                    device = mesh_device_->impl().get_device(coord);
                    break;
                }
            }
            if (!device) {
                continue;  // No local work for this host
            }
            auto* program_ptr = &program;
            const auto* per_device = per_device_runtime_args_of(coord_range);
            launch_thread_pool_->enqueue(
                [this, coord_range, program_ptr, blocking, per_device, kernel_config_buffer]() {
                    dispatch_program(coord_range, *program_ptr, blocking, per_device, kernel_config_buffer);
                },
                device->id());
        }
        launch_thread_pool_->wait();
    } else {
        // Single device: sequential launch
        for (auto& [coord_range, program] : range_program_map) {
            dispatch_program(
                coord_range, program, blocking, per_device_runtime_args_of(coord_range), kernel_config_buffer);
        }
    }
}

MeshEvent SDMeshCommandQueue::enqueue_record_event(
    ttsl::Span<const SubDeviceId>, const std::optional<MeshCoordinateRange>& device_range) {
    // Slow dispatch records no event; the id says how many workloads this queue had enqueued
    return MeshEvent(num_workloads_enqueued_, *this, device_range.value_or(MeshCoordinateRange(mesh_device_->shape())));
}

MeshEvent SDMeshCommandQueue::enqueue_record_event_to_host_nolock(
    ttsl::Span<const SubDeviceId>, const std::optional<MeshCoordinateRange>& device_range) {
    // Slow dispatch records no event; the id says how many workloads this queue had enqueued
    return MeshEvent(num_workloads_enqueued_, *this, device_range.value_or(MeshCoordinateRange(mesh_device_->shape())));
}

MeshEvent SDMeshCommandQueue::enqueue_record_event_to_host(
    ttsl::Span<const SubDeviceId> sub_device_ids, const std::optional<MeshCoordinateRange>& device_range) {
    // No synchronization is needed for slow dispatch, so we can call the non-locking version.
    return this->enqueue_record_event_to_host_nolock(sub_device_ids, device_range);
}

void SDMeshCommandQueue::enqueue_wait_for_event(const MeshEvent& sync_event) {
    auto lock = lock_api_function_();
    drain_emule_run(mesh_device_, get_target_device_type(), this);
    // Slow dispatch records no event. Without asynchronous dispatch a queue's next workload waits for its previous one,
    // so the work the event follows has finished if the recording queue has enqueued anything since; otherwise it has
    // finished once that queue's cores are idle. With asynchronous dispatch the queue only tracks the cores of all its
    // outstanding workloads, so the wait also covers workloads enqueued after the event: a later workload on the
    // recording queue must not depend on the waiter.
    auto& event_cq =
        dynamic_cast<SDMeshCommandQueue&>(mesh_device_->mesh_command_queue(sync_event.impl().mesh_cq_id()));
    if (event_cq.asynchronous_slow_dispatch_enabled_ || (event_cq.num_workloads_enqueued_ == sync_event.impl().id())) {
        event_cq.wait_for_cores_idle();
    }
    if (&event_cq != this) {
        wait_for_cores_idle();
    }
}

void SDMeshCommandQueue::enqueue_write_dram_core_counter(
    ttsl::Span<const DeviceMemoryAddress> targets,
    uint32_t value,
    bool /*blocking*/,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    if (this->get_target_device_type() == tt::TargetDevice::Mock) {
        return;
    }
    // No lock_api_function_() here: the caller (TensorPrefetcherManager) already holds
    // the MeshDevice api lock across this write and the sequence it is part of, and that lock is
    // non-recursive, so re-locking would self-deadlock. See the declaration's contract.
    TT_FATAL(sub_device_ids.empty(), "Sub-device IDs are not supported for slow dispatch");

    // Slow-dispatch analog of the fast-dispatch leading dispatch wait: ensure any
    // prior program touching this address space (and prior synchronous buffer
    // writes) is complete before the counter is bumped.
    wait_for_cores_idle();

    for (const auto& target : targets) {
        if (!mesh_device_->impl().is_local(target.device_coord)) {
            continue;
        }
        IDevice* device = mesh_device_->impl().get_device(target.device_coord);
        // target.address is the full device destination (caller pre-applies the
        // DRAM L1 NOC offset). write_core is synchronous, so `blocking` is moot.
        mesh_device_->impl().metal_env().get_cluster().write_core(
            &value, sizeof(value), tt_cxy_pair(device->id(), target.virtual_core_coord), target.address);
    }
}

void SDMeshCommandQueue::finish(ttsl::Span<const SubDeviceId>) {
    const std::array finished_sub_device_ids{SubDeviceId{0}};
    ReleasedWorkloads released;
    if (this->get_target_device_type() == tt::TargetDevice::Mock) {
        // Mock devices run nothing, but the workloads held for this queue are still released here.
        auto lock = lock_api_function_();
        this->release_held_workloads_nolock(released, finished_sub_device_ids);
        return;
    }
    auto lock = lock_api_function_();
    wait_idle_nolock();

    // Barrier across all active hosts of the mesh
    active_distributed_context_->barrier();

    this->release_held_workloads_nolock(released, finished_sub_device_ids);
}

void SDMeshCommandQueue::finish_nolock(ttsl::Span<const SubDeviceId>) {}

void SDMeshCommandQueue::wait_idle_nolock() {
    drain_emule_run(mesh_device_, get_target_device_type(), this);
    wait_for_cores_idle();
    auto& cluster = mesh_device_->impl().metal_env().get_cluster();
    for (auto device_id : mesh_device_->get_device_ids()) {
        cluster.dram_barrier(device_id);
        cluster.l1_barrier(device_id);
    }
}

void SDMeshCommandQueue::wait_for_held_workloads_nolock() {
    if (this->get_target_device_type() == tt::TargetDevice::Mock) {
        return;
    }
    wait_idle_nolock();
}

const distributed::multihost::DistributedContext* SDMeshCommandQueue::distributed_context() const {
    return active_distributed_context_.get();
}

void SDMeshCommandQueue::reset_worker_state(
    bool, uint32_t, const std::vector<std::pair<CoreRangeSet, uint32_t>>&, ttsl::Span<const uint32_t>) {}

void SDMeshCommandQueue::record_begin(const MeshTraceId&, const std::shared_ptr<MeshTraceDescriptor>&) {
    TT_THROW("Not supported for slow dispatch");
}

void SDMeshCommandQueue::record_end() { TT_THROW("Not supported for slow dispatch"); }

void SDMeshCommandQueue::enqueue_trace(const MeshTraceId&, bool) { TT_THROW("Not supported for slow dispatch"); }

void SDMeshCommandQueue::enable_asynchronous_slow_dispatch() { asynchronous_slow_dispatch_enabled_ = true; }

void SDMeshCommandQueue::disable_asynchronous_slow_dispatch() {
    auto lock = lock_api_function_();
    wait_for_cores_idle();
    asynchronous_slow_dispatch_enabled_ = false;
}

}  // namespace tt::tt_metal::distributed
