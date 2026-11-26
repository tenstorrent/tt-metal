// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/fmt.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/dispatch_context.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/mesh_device_view.hpp>

#include <algorithm>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "mesh_device_impl.hpp"
#include "mesh_device_view_impl.hpp"
#include "tt-metalium/execution/mesh_command_queue.hpp"
#include "fd_mesh_command_queue.hpp"
#include "sd_mesh_command_queue.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/device/device_manager.hpp"
#include "impl/device/device_impl.hpp"
#include "impl/dispatch/cq_shared_state.hpp"
#include "impl/dispatch/dispatch_core_manager.hpp"
#include "impl/dispatch/system_memory_manager.hpp"
#include "impl/internal/service/service_core_manager_impl.hpp"
#include <internal/service/service_core_manager.hpp>
#include "llrt/hal/generated/dev_msgs.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/llrt.hpp"
#include "tt_cluster.hpp"

namespace tt::tt_metal::experimental {

struct DispatchContext::StashedQueues {
    std::vector<std::unique_ptr<distributed::MeshCommandQueueBase>> queues;
};

namespace {

// One resident L1 allocation whose data sits on a core that fast dispatch is about to claim.
struct FdL1Conflict {
    ChipId chip;
    CoreCoord core;
    const char* ledger;  // "chip" / "mesh" / "chip arena" / "mesh arena": which bookkeeping recorded it
    const char* kind;    // "per-core" / "lockstep-sharded" / "lockstep-nd-sharded" / "interleaved" / "arena"
    DeviceAddr address;  // the allocation's address on this core; reported, never used to decide
    DeviceAddr bytes_per_core;
    uint32_t num_cores;  // how many cores the allocation spans (0 = every L1 bank, i.e. interleaved)
};

// Does this buffer hold data in L1 on `core`? Addresses are irrelevant here. A lockstep buffer
// reserves its address range on every bank, but its bytes live only on its shard grid, so the
// shared free list cannot answer this question and the buffer object has to.
bool l1_buffer_touches_core(const Buffer& buffer, const CoreCoord& core) {
    // L1_SMALL is its own region at the top of the bank, but it is still L1 on the claimed core, so it
    // counts. DRAM / TRACE are not L1.
    if (buffer.buffer_type() != BufferType::L1 && buffer.buffer_type() != BufferType::L1_SMALL) {
        return false;
    }
    if (buffer.has_shard_spec()) {
        return buffer.shard_spec().grid().contains(core);
    }
    if (const auto& distribution = buffer.buffer_distribution_spec(); distribution.has_value()) {
        // cores() is every core the spec was configured with; only cores_with_data() received a shard.
        const auto& cores = distribution->cores_with_data();
        return std::find(cores.begin(), cores.end(), core) != cores.end();
    }
    // Interleaved: pages are spread round-robin over every L1 bank, so the buffer is attributed to every
    // core. Deliberately conservative for a buffer with fewer pages than banks: L1 bank ids are shuffled
    // across cores, so which cores such a buffer lands on is not something the caller can predict.
    return true;
}

const char* l1_buffer_kind(const Buffer& buffer) {
    const bool l1_small = buffer.buffer_type() == BufferType::L1_SMALL;
    if (per_core_allocation::is_per_core_allocation(buffer)) {
        return "per-core";
    }
    if (buffer.has_shard_spec()) {
        return l1_small ? "L1_SMALL lockstep-sharded" : "lockstep-sharded";
    }
    if (buffer.buffer_distribution_spec().has_value()) {
        return l1_small ? "L1_SMALL lockstep-nd-sharded" : "lockstep-nd-sharded";
    }
    return l1_small ? "L1_SMALL interleaved" : "interleaved";
}

// Append one conflict per L1 or L1_SMALL buffer, and per persistent-arena region, that `allocator` has placed on
// `core`, at any address. Buffers are attributed to cores by their shard grid, not by the free list, so
// a lockstep tensor sharded elsewhere does not count even though it reserves the same address range on
// this bank (the "lockstep false positive").
void collect_conflicts(
    const AllocatorImpl& allocator,
    const char* ledger,
    const char* arena_ledger,
    ChipId chip,
    const CoreCoord& core,
    std::vector<FdL1Conflict>& conflicts) {
    if (!allocator.has_bank(BufferType::L1, core)) {
        return;
    }

    // Fast path. Every allocated L1 buffer's address is recorded in a free list (lockstep, or this bank's
    // per-core list under HYBRID). An empty free list for this bank means no L1 buffer can be on this
    // core. L1_SMALL has its own manager that this list doesn't see, so any L1_SMALL allocation on this
    // allocator also forces the walk below.
    const uint32_t bank = allocator.get_bank_ids_from_logical_core(BufferType::L1, core).at(0);
    const bool any_l1_on_bank = allocator.get_lowest_occupied_l1_address(bank).has_value();
    const bool any_l1_small = allocator.get_statistics(BufferType::L1_SMALL).total_allocated_bytes > 0;
    if (any_l1_on_bank || any_l1_small) {
        // get_allocated_buffers() copies the set under the allocator mutex; the Buffer pointers are
        // dereferenced without it. A manual fast-dispatch session is entered from one host thread with
        // no concurrent allocation, which is the contract this preflight relies on.
        for (Buffer* buffer : allocator.get_allocated_buffers()) {
            if (buffer == nullptr || !l1_buffer_touches_core(*buffer, core)) {
                continue;
            }
            // get_per_core_address TT_FATALs for a core the buffer does not span; the grid test above
            // guarantees it does.
            const DeviceAddr address = per_core_allocation::is_per_core_allocation(*buffer)
                                           ? per_core_allocation::get_per_core_address(*buffer, core)
                                           : static_cast<DeviceAddr>(buffer->address());
            conflicts.push_back(
                {chip,
                 core,
                 ledger,
                 l1_buffer_kind(*buffer),
                 address,
                 buffer->aligned_size_per_bank(),
                 buffer->num_cores().value_or(0)});
        }
    }

    // Arena regions are not Buffer objects and are tracked per core, so they are read directly.
    for (const auto& range : allocator.persistent_l1().occupied_ranges(core)) {
        conflicts.push_back({chip, core, arena_ledger, "arena", range.first, range.second - range.first, 1});
    }
}

}  // namespace

// Define the static member with custom deleter
std::unique_ptr<DispatchContext, DispatchContext::Deleter> DispatchContext::dispatch_context_ptr_ = nullptr;

DispatchContext::~DispatchContext() = default;

void DispatchContext::reset() {
    num_fd_inits_ = 0;
    fast_dispatch_enabled_ = false;
    stashed_sd_queues_.reset();
}

DispatchContext& DispatchContext::get() {
    if (!dispatch_context_ptr_) {
        dispatch_context_ptr_ = std::unique_ptr<DispatchContext, Deleter>(new DispatchContext());
    }
    return *dispatch_context_ptr_;
}

bool DispatchContext::is_fast_dispatch_session_active() const { return num_fd_inits_ > 0; }

DispatchCoreAxis DispatchContext::get_dispatch_core_axis(distributed::MeshDevice* mesh_device) const {
    return mesh_device->impl().metal_context().get_dispatch_core_config().get_dispatch_core_axis();
}

void DispatchContext::initialize_fast_dispatch(distributed::MeshDevice* mesh_device) {
    initialize_fast_dispatch(mesh_device, FastDispatchSetupOptions{});
}

namespace {

// Preflight helpers. Free functions rather than members: they read no DispatchContext state, and
// keeping them file-local keeps FdL1Conflict out of the public header.
std::vector<FdL1Conflict> find_fd_l1_conflicts(
    MetalContext& metal_context,
    distributed::MeshDevice* mesh_device,
    const std::vector<::tt::tt_metal::Device*>& devices) {
    auto& dispatch_core_manager = metal_context.get_dispatch_core_manager();

    // Lockstep allocations live in the allocator of the MeshDevice view that
    // created them. Walk the live tree rooted at the system mesh so this check
    // does not depend on HYBRID mirroring them into each physical allocator.
    std::vector<distributed::MeshDevice*> mesh_views;
    distributed::MeshDevice* root = mesh_device;
    while (root->get_parent_mesh()) {
        root = root->get_parent_mesh().get();
    }
    std::function<void(distributed::MeshDevice*)> collect_views = [&](distributed::MeshDevice* mesh) {
        // A remote-only view (including one not yet fully initialized) has no
        // local devices, SubDeviceManagerTracker, or allocator on this host.
        if (mesh->is_initialized() && !mesh->get_device_ids().empty()) {
            mesh_views.push_back(mesh);
        }
        for (const auto& submesh : mesh->get_submeshes()) {
            collect_views(submesh.get());
        }
    };
    collect_views(root);

    std::vector<FdL1Conflict> conflicts;
    for (auto* device : devices) {
        std::vector<distributed::MeshDevice*> views_over_device;
        for (distributed::MeshDevice* view : mesh_views) {
            for (auto* view_device : view->get_view().impl().get_devices()) {
                if (view_device->id() == device->id()) {
                    views_over_device.push_back(view);
                    break;
                }
            }
        }
        // MeshDevice::allocator_impl() is the default sub-device manager's allocator, so buffers under any
        // other manager would be invisible below. Sub-device managers aren't supported with manual fast
        // dispatch, so refuse rather than walk an incomplete ledger. Loads during a session are already
        // refused (MeshDeviceImpl::load_sub_device_manager); this catches a manager loaded before one.
        for (distributed::MeshDevice* view : views_over_device) {
            if (view->get_active_sub_device_manager_id() != view->get_default_sub_device_manager_id()) {
                TT_THROW(
                    "Fast-dispatch L1 preflight does not support a live non-default sub-device manager on mesh {}: "
                    "its buffers are not visible to the preflight. Sub-device managers are not supported with "
                    "manual Fast Dispatch.",
                    view->id());
            }
        }

        // The cores fast dispatch has claimed on this chip, asked of the dispatch core manager as one set
        // rather than by named roles. Assignment is lazy, so this is what init_command_queue_host() has
        // assigned by now, before any firmware is written. When every active device is MMIO-attached,
        // that is every core dispatch uses. Otherwise the tunneled split-dispatch roles (prefetcher_d,
        // fabric_mux) are assigned later, inside initialize_dispatch_firmware(), and are not covered here;
        // initialize_fast_dispatch refuses any device that isn't MMIO-attached before this runs.
        for (const CoreCoord& core : dispatch_core_manager.get_assigned_dispatch_cores(device->id())) {
            // Per-core buffers are recorded in the chip's allocator; lockstep buffers in the allocator
            // of the mesh view that created them (the HYBRID mirror marks ranges but registers no
            // Buffer). Each ledger is walked for buffers whose data is on this core.
            collect_conflicts(*device->allocator_impl(), "chip", "chip arena", device->id(), core, conflicts);
            for (distributed::MeshDevice* view : views_over_device) {
                collect_conflicts(*view->allocator_impl(), "mesh", "mesh arena", device->id(), core, conflicts);
            }
        }
    }
    return conflicts;
}

std::string format_fd_l1_conflicts(const std::vector<FdL1Conflict>& conflicts) {
    std::string report;
    for (const auto& conflict : conflicts) {
        const std::string span =
            conflict.num_cores == 0 ? std::string("every L1 bank") : fmt::format("{} core(s)", conflict.num_cores);
        report += fmt::format(
            "  chip {} dispatch core ({},{}): {} ledger: {} allocation at 0x{:X}, {} B/core, spans {}\n",
            conflict.chip,
            conflict.core.x,
            conflict.core.y,
            conflict.ledger,
            conflict.kind,
            conflict.address,
            conflict.bytes_per_core,
            span);
    }
    return report;
}

}  // namespace

void DispatchContext::unwind_failed_fd_setup(
    MetalContext& context, const std::vector<::tt::tt_metal::Device*>& devices) {
    for (::tt::tt_metal::Device* device : devices) {
        device->command_queue_programs_.clear();
        device->command_queues_.clear();
        // Drop the fast-dispatch SystemMemoryManager that init_command_queue_host() installed, after the
        // queues that reference it. Device::sysmem_manager() creates a fresh one on demand.
        device->sysmem_manager_.reset();
    }
    context.set_fast_dispatch_mode(false);
}

void DispatchContext::initialize_fast_dispatch(
    distributed::MeshDevice* mesh_device, const FastDispatchSetupOptions& options) {
    // If the mesh device is inactive, do not attempt to initialize fast dispatch.
    if (mesh_device->get_device_ids().empty()) {
        return;
    }

    auto& mesh_device_impl = mesh_device->impl();
    auto& metal_context = mesh_device_impl.metal_context();
    auto& metal_env = mesh_device_impl.metal_env();
    const auto& cluster = metal_env.get_cluster();

    // Mock/emulated devices skip firmware/dispatch entirely, so there is no real hardware to
    // toggle between Slow and Fast Dispatch. Treat the transition as a no-op to avoid touching
    // dispatch cores/command queues that are never created for these targets (init_command_queue_host
    // leaves command_queues_ empty on mock/emulated), which otherwise segfaults on teardown.
    // See https://github.com/tenstorrent/tt-metal/issues/50634.
    if (!cluster.runs_dispatch_firmware()) {
        return;
    }

    fast_dispatch_enabled_ = metal_env.get_rtoptions().get_fast_dispatch();
    TT_FATAL(
        !fast_dispatch_enabled_,
        "Fast Dispatch can only be manually enabled when running the workload with Slow Dispatch mode.");
    TT_FATAL(
        num_fd_inits_ == 0,
        "Fast Dispatch is already manually initialized. Terminate the current manual Fast Dispatch session before "
        "initializing another one.");
    TT_FATAL(
        cluster.is_ubb_galaxy() || cluster.arch() == tt::ARCH::BLACKHOLE,
        "Manually setting up and tearing down Fast Dispatch is only supported on Galaxy and Blackhole clusters.");

    const auto& device_manager = metal_context.device_manager();
    const auto& active_devices = device_manager->get_all_active_devices();

    // Every active device must be MMIO-attached. Dispatch then uses the single-chip topology, whose roles
    // are all assigned by init_command_queue_host(), before the L1 preflight below. A remote chip's
    // split-dispatch roles (prefetcher_d, fabric_mux) are assigned only while the firmware is built, after
    // the preflight, so it could not see them. Checked before Fast Dispatch is enabled: nothing to unwind.
    for (const auto& dev : active_devices) {
        TT_FATAL(
            dev->is_mmio_capable(),
            "Manual Fast Dispatch supports only MMIO-attached devices; device {} is reached through another chip.",
            dev->id());
    }

    uint8_t num_hw_cqs = active_devices[0]->num_hw_cqs();

    // Drain pending SD work while the SD queues still own the workers. Bringing up the dispatch firmware rewrites
    // every worker's mailboxes, so a workload still running then would finish against an FD launch message, and
    // its cleared go would also read as done to this drain.
    for (auto& cq : mesh_device_impl.mesh_command_queues_) {
        cq->finish();
    }
    // The firmware bring-up covers every active chip, not just this mesh's, so other mesh views over those chips
    // may still have slow dispatch work running. Wait on the chips' workers directly, since those queues are not
    // reachable from here.
    for (const auto& dev : active_devices) {
        auto workers = dev->dispatch_mode_worker_cores();
        tt::llrt::internal_::wait_until_cores_done(metal_context, dev->id(), dev_msgs::RUN_MSG_GO, workers, 0);
    }

    // Enable Fast Dispatch and reinitialize dispatch managers to pick up FD core descriptor before allocating cores
    metal_context.set_fast_dispatch_mode(true);

    try {
        for (const auto& dev : active_devices) {
            TT_FATAL(dev->num_hw_cqs() == num_hw_cqs, "All devices must have the same number of command queues.");
            dev->init_command_queue_host();
        }

        // Dispatch cores are assigned, but no fast-dispatch firmware has been written yet. Dispatch
        // cores may not hold L1 allocations while fast dispatch is active, at any address, so refuse
        // now if any do.
        const auto conflicts = find_fd_l1_conflicts(metal_context, mesh_device, active_devices);
        if (!conflicts.empty()) {
            const std::string report = format_fd_l1_conflicts(conflicts);
            if (!options.allow_destructive) {
                TT_THROW(
                    "Fast dispatch would claim dispatch cores that hold resident L1 (tt-blaze #2019):\n{}"
                    "L1 allocations may not live on a dispatch core while a fast-dispatch session is active. "
                    "Free or relocate them before entering fast dispatch, or pass allow_destructive=true to "
                    "proceed and accept that the listed L1 may be corrupted.",
                    report);
            }
            log_warning(
                tt::LogAlways,
                "allow_destructive=true: fast-dispatch bring-up may overwrite resident L1 on dispatch cores:\n{}",
                report);
        }
    } catch (...) {
        unwind_failed_fd_setup(metal_context, active_devices);
        throw;
    }

    // Query the number of command queues requested
    device_manager->initialize_dispatch_firmware(/*force_recreate_topology=*/true);

    // Stash the SD queues for restoration on terminate
    for (const auto& dev : active_devices) {
        dev->set_smc_dispatch_telemetry_slow_dispatch_enabled(false);
    }
    stashed_sd_queues_ = std::make_unique<StashedQueues>();
    for (auto& cq : mesh_device_impl.mesh_command_queues_) {
        stashed_sd_queues_->queues.push_back(std::move(cq));
    }
    mesh_device_impl.mesh_command_queues_.clear();
    mesh_device_impl.mesh_command_queues_.reserve(num_hw_cqs);

    // The dispatch cores have left the compute grid. The fast-dispatch queues count GO acks from the default
    // sub-device, which must now match the grid the dispatcher multicasts to.
    mesh_device_impl.refresh_compute_grid();

    auto cq_shared_state = std::make_shared<CQSharedState>();
    cq_shared_state->sub_device_cq_owner.resize(1);

    for (std::size_t cq_id = 0; cq_id < num_hw_cqs; cq_id++) {
        mesh_device_impl.mesh_command_queues_.push_back(std::make_unique<distributed::FDMeshCommandQueue>(
            mesh_device,
            cq_id,
            mesh_device_impl.dispatch_thread_pool_,
            mesh_device_impl.reader_thread_pool_,
            cq_shared_state,
            std::bind(&distributed::MeshDeviceImpl::lock_api, &mesh_device_impl),
            mesh_device_impl.active_distributed_context_));
    }
    fast_dispatch_enabled_ = true;
    num_fd_inits_++;
}

void DispatchContext::terminate_fast_dispatch(distributed::MeshDevice* mesh_device) {
    // If the mesh device is inactive, do not attempt to terminate fast dispatch.
    if (mesh_device->get_device_ids().empty()) {
        return;
    }

    auto& mesh_device_impl = mesh_device->impl();
    auto& metal_context = mesh_device_impl.metal_context();
    const auto& cluster = mesh_device_impl.metal_env().get_cluster();

    // Mirror initialize_fast_dispatch: the FD/SD toggle is a no-op on mock/emulated targets, so
    // there is nothing to tear down. See https://github.com/tenstorrent/tt-metal/issues/50634.
    if (!cluster.runs_dispatch_firmware()) {
        return;
    }

    TT_FATAL(fast_dispatch_enabled_, "Can only manually terminate fast dispatch after initializing it.");
    TT_FATAL(num_fd_inits_ == 1, "Fast Dispatch termination requires exactly one active manual Fast Dispatch session.");

    const auto& device_manager = metal_context.device_manager();
    const auto& active_devices = device_manager->get_all_active_devices();

    // Submeshes created during the session have their own FD queues, and stopping dispatch would strand their captures.
    distributed::MeshDevice* root = mesh_device;
    while (root->get_parent_mesh()) {
        root = root->get_parent_mesh().get();
    }
    std::function<void(distributed::MeshDevice*)> check_no_capture = [&](distributed::MeshDevice* view) {
        for (const auto& cq : view->impl().mesh_command_queues_) {
            TT_FATAL(!cq->trace_id().has_value(), "Terminate cannot be used with tracing (mesh {})", view->id());
        }
        for (const auto& submesh : view->get_submeshes()) {
            check_no_capture(submesh.get());
        }
    };
    check_no_capture(root);
    mesh_device_impl.mesh_command_queues_.clear();

    // Restore stashed SD queues to preserve pre-FD state (e.g. asynchronous_slow_dispatch_enabled_)
    TT_FATAL(
        stashed_sd_queues_ && !stashed_sd_queues_->queues.empty(),
        "No stashed SD queues to restore; was initialize_fast_dispatch called?");
    for (auto& cq : stashed_sd_queues_->queues) {
        mesh_device_impl.mesh_command_queues_.push_back(std::move(cq));
    }
    stashed_sd_queues_.reset();
    for (const auto& dev : active_devices) {
        dev->set_smc_dispatch_telemetry_slow_dispatch_enabled(true);
    }

    // Skipped after an L1 ECC halt, as in DispatchKernelInitializer::teardown.
    if (!metal_context.l1_ecc_halt_detected()) {
        for (const auto& dev : active_devices) {
            for (int cq_id = 0; cq_id < dev->num_hw_cqs(); cq_id++) {
                dev->command_queues_[cq_id].get()->terminate();
            }
        }

        for (const auto& dev : active_devices) {
            auto dispatch_cores = device_manager->get_virtual_dispatch_cores(dev->id());
            tt::llrt::internal_::wait_until_cores_done(
                metal_context, dev->id(), dev_msgs::RUN_MSG_GO, dispatch_cores, 0);
        }

        // Fast dispatch advanced each worker's launch read pointer, but slow dispatch launches into slot 0 and polls
        // go row 0 slot 0. Put the workers back in the state slow dispatch firmware init leaves them in.
        for (const auto& dev : active_devices) {
            dev->reset_worker_mailboxes(dev_msgs::DISPATCH_MODE_HOST);
        }
    }

    // HWCommandQueue holds a reference to sysmem_manager_. Clear now so any future
    // init_command_queue_host call can safely replace sysmem_manager_ without dangling references
    for (const auto& device : active_devices) {
        device->command_queue_programs_.clear();
        device->command_queues_.clear();
    }

    fast_dispatch_enabled_ = false;

    // Disable Fast Dispatch and reinitialize dispatch managers to pick up SD core descriptor
    metal_context.set_fast_dispatch_mode(false);
    // The dispatch cores rejoin the compute grid, except those still claimed as service cores.
    mesh_device_impl.refresh_compute_grid();
    auto& service_cores = metal_context.get_service_core_manager().impl();
    if (service_cores.has_any_claims()) {
        service_cores.track_capped_mesh(mesh_device->shared_from_this());
    }
    num_fd_inits_--;
}

void DispatchContext::set_configure_only(distributed::MeshDevice* mesh_device, bool enable) {
    TT_FATAL(
        !mesh_device->impl().metal_env().get_rtoptions().get_fast_dispatch(),
        "{} can only be called when Fast Dispatch is disabled.",
        __func__);
    auto& sd_mesh_cq = dynamic_cast<distributed::SDMeshCommandQueue&>(mesh_device->mesh_command_queue(0));
    sd_mesh_cq.set_configure_only(enable);
}

void DispatchContext::enable_asynchronous_slow_dispatch(distributed::MeshDevice* mesh_device) {
    TT_FATAL(
        !mesh_device->impl().metal_env().get_rtoptions().get_fast_dispatch(),
        "{} can only be called when Fast Dispatch is disabled.",
        __func__);
    auto& sd_mesh_cq = dynamic_cast<distributed::SDMeshCommandQueue&>(mesh_device->mesh_command_queue(0));
    sd_mesh_cq.enable_asynchronous_slow_dispatch();
}

void DispatchContext::disable_asynchronous_slow_dispatch(distributed::MeshDevice* mesh_device) {
    TT_FATAL(
        !mesh_device->impl().metal_env().get_rtoptions().get_fast_dispatch(),
        "{} can only be called when Fast Dispatch is disabled.",
        __func__);
    auto& sd_mesh_cq = dynamic_cast<distributed::SDMeshCommandQueue&>(mesh_device->mesh_command_queue(0));
    sd_mesh_cq.disable_asynchronous_slow_dispatch();
}

bool DispatchContext::is_asynchronous_slow_dispatch_enabled(distributed::MeshDevice* mesh_device) const {
    auto& sd_mesh_cq = dynamic_cast<distributed::SDMeshCommandQueue&>(mesh_device->mesh_command_queue(0));
    return sd_mesh_cq.is_asynchronous_slow_dispatch_enabled();
}

}  // namespace tt::tt_metal::experimental
