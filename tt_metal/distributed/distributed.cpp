// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <utility>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include "mesh_device_impl.hpp"
#include "mesh_event_impl.hpp"
#include "mesh_command_queue_base.hpp"
#include "mesh_workload_impl.hpp"
#include <tt-metalium/workload/program.hpp>
#include "dispatch/host_cq.hpp"
#include <internal/service/service_core_manager.hpp>
#include "impl/internal/service/service_core_manager_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/dispatch/dry_run_device.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/program/slow_dispatch.hpp"
#include "llrt/tt_cluster.hpp"
#ifdef TT_METAL_USE_EMULE
#include "emulated_program_runner.hpp"  // emule::note_fd_enqueue
#endif

namespace tt::tt_metal::distributed {

void EnqueueMeshWorkload(MeshCommandQueue& mesh_cq, MeshWorkload& mesh_workload, bool blocking) {
    // Short-circuit for inactive MeshDevices: skip compile/load/command generation,
    // but still forward to the queue so DummyMeshCommandQueue releases held workloads.
    if (mesh_cq.device()->get_device_ids().empty()) {
        mesh_cq.enqueue_mesh_workload(mesh_workload, blocking);
        return;
    }
    // A dry run on a mock queues the workload's kernel builds and launches nothing (experimental/dry_run.hpp).
    if (internal::dry_run::active(mesh_cq.device())) {
        mesh_workload.impl().queue_builds(mesh_cq.device());
        return;
    }

    // Route service workloads to the SD path. Done here, not in add_program, because the physical
    // device needed to device-scope the service-core check is only known at enqueue. Common case -
    // no service claimed so skip entirely.
    //
    // No-mixing contract: a workload is entirely a service workload (every program on claimed service
    // cores) or entirely a normal one.
    auto& mesh_impl = mesh_cq.device()->impl();
    auto& svc = mesh_impl.metal_context().get_service_core_manager();
    auto& programs = mesh_workload.impl().get_programs();
    if (svc.impl().has_any_claims()) {
        // Classify the workload as service vs normal once and cache it on the workload, so steady-state
        // re-enqueues skip the O(programs*coords*cores) scan (see is_service_workload_ for why
        // classify-once stays correct across re-enqueues).
        auto& is_service_workload = mesh_workload.impl().is_service_workload_;
        if (!is_service_workload.has_value()) {
            bool saw_service = false;
            bool saw_normal = false;
            for (auto& [device_range, program] : programs) {
                const auto logical_cores = program.impl().logical_cores();
                size_t service_cores = 0;
                size_t total_cores = 0;
                for (const auto& coord : device_range) {
                    // On a mesh several hosts share, a range spans the co-owners' chips, which get_device
                    // refuses; this process classifies (and dispatches) only its own.
                    if (!mesh_cq.device()->impl().is_local(coord)) {
                        continue;
                    }
                    auto* device = mesh_cq.device()->impl().get_device(coord);
                    if (device == nullptr) {
                        continue;
                    }
                    for (const auto& per_type : logical_cores) {
                        for (const auto& core : per_type) {
                            ++total_cores;
                            if (svc.impl().is_service_core(device->id(), core)) {
                                ++service_cores;
                            }
                        }
                    }
                }
                // Level 1: a program targets only claimed service cores or only worker-grid cores, never a
                // mix. This also catches a core claimed on some devices in the range but not others.
                TT_FATAL(
                    service_cores == 0 || service_cores == total_cores,
                    "MeshWorkload program spans both service and worker-grid cores ({}/{} placements are claimed "
                    "service cores). A program must target only claimed service cores (on every device in its "
                    "range) or only worker-grid cores.",
                    service_cores,
                    total_cores);
                const bool program_is_service = service_cores > 0;
                // Level 2: the workload is all-service or all-normal, not a mix of the two.
                saw_service |= program_is_service;
                saw_normal |= !program_is_service;
                TT_FATAL(
                    !(saw_service && saw_normal),
                    "MeshWorkload mixes service and normal programs. A workload must be entirely service (all "
                    "programs on claimed service cores) or entirely normal (all on the worker grid).");
            }
            is_service_workload = saw_service;
        }

        if (is_service_workload.value()) {
            TT_FATAL(
                !mesh_workload.impl().has_per_device_runtime_args(),
                "Per-device runtime args are not supported for service workloads");
            // Service workload: dispatch each program via SD, bypassing FD. Re-confirm each core is still
            // a claimed service core (this loop runs every enqueue, unlike the cached scan): guards the
            // cached classification against a core released between enqueues, failing loudly instead of
            // SD-launching onto an unclaimed core.
            for (auto& [device_range, program] : programs) {
                for (const auto& coord : device_range) {
                    auto* device = mesh_cq.device()->impl().get_device(coord);
                    TT_FATAL(
                        device != nullptr,
                        "EnqueueMeshWorkload: service program targets mesh coordinate {} with no local device",
                        coord);
                    for (const auto& per_type : program.impl().logical_cores()) {
                        for (const auto& core : per_type) {
                            TT_FATAL(
                                svc.impl().is_service_core(device->id(), core),
                                "EnqueueMeshWorkload: service workload targets core {} on device {} that is not a "
                                "claimed service core (released since a prior enqueue?).",
                                core,
                                device->id());
                            svc.impl().mark_launched(device->id(), core);  // launch-once
                        }
                    }
                    tt::tt_metal::slow_dispatch::LaunchProgramAsync(*device, program, /*force_slow_dispatch=*/true);
                }
            }
            return;
        }
    }

    auto& env = mesh_impl.metal_env();
    // Fail on an unbound CB before either dispatch mode writes anything to the device.
    mesh_workload.impl().check_circular_buffers_bound();
    if (env.get_rtoptions().get_fast_dispatch()) {
        mesh_workload.impl().compile(mesh_cq.device());
        // Refuse before writing binaries: written ones stay in flight until dispatch, so a workload refused after
        // writing them could never be enqueued again.
        mesh_workload.impl().check_single_sub_device(mesh_cq.device());
        mesh_workload.impl().load_binaries(mesh_cq);
        mesh_workload.impl().generate_dispatch_commands(mesh_cq);
#ifdef TT_METAL_USE_EMULE
        // The emulator pairs each record with the next launch of the program, so it is taken before the enqueue
        // (the emulated dispatcher can launch during the enqueue's host writes). A trace capture launches nothing
        // and its replays have no enqueue behind them, so a capture records nothing.
        if (env.get_cluster().get_target_device_type() == tt::TargetDevice::Emule && !mesh_cq.trace_id().has_value()) {
            for (auto& [device_range, program] : programs) {
                for (const auto& coord : device_range) {
                    if (auto* device = mesh_cq.device()->impl().get_device(coord)) {
                        emule::note_fd_enqueue(device, program);
                    }
                }
            }
        }
#endif
    } else if (env.get_cluster().get_target_device_type() == tt::TargetDevice::Mock) {
        // Slow dispatch normally JIT-compiles and checks the KERNEL_CONFIG window inside LaunchProgram, but the SD
        // mesh CQ short-circuits for mock devices (no hardware to dispatch to). Do both here so kernel artifacts are
        // still produced and an oversized program still fails; the SD CQ then no-ops the skipped dispatch.
        // Mock only, not is_mock_or_emulated(): Emule builds kernels via its own host-JIT path.
        mesh_workload.impl().compile(mesh_cq.device());
        if (!mesh_workload.impl().fits_kernel_config_window()) {
            mesh_workload.impl().throw_kernel_config_window_overflow(mesh_cq.device());
        }
    }
    mesh_cq.enqueue_mesh_workload(mesh_workload, blocking);
}

void EventSynchronize(const MeshEvent& event) {
    if (!event.device()->impl().metal_env().get_rtoptions().get_fast_dispatch()) {
        // Slow dispatch records no event, so wait for the recording queue's workloads to finish.
        event.device()->mesh_command_queue(event.impl().mesh_cq_id()).enqueue_wait_for_event(event);
        return;
    }
    // The completion-queue reader thread advances the event counter; if it failed, the counter never moves.
    auto* mesh_cq = dynamic_cast<MeshCommandQueueBase*>(&event.device()->mesh_command_queue(event.impl().mesh_cq_id()));
    TT_FATAL(mesh_cq != nullptr, "MeshCommandQueue is not a MeshCommandQueueBase");
    for (const auto& coord : event.impl().device_range()) {
        auto* physical_device = event.device()->impl().get_device(coord);
        while (host_cq(*physical_device, event.impl().mesh_cq_id()).last_completed_event() < event.impl().id()) {
            mesh_cq->throw_if_reader_failed();
        }
    }
}

bool EventQuery(const MeshEvent& event) {
    if (!event.device()->impl().metal_env().get_rtoptions().get_fast_dispatch()) {
        return true;
    }
    bool event_completed = true;
    for (const auto& coord : event.impl().device_range()) {
        auto* physical_device = event.device()->impl().get_device(coord);
        event_completed &=
            host_cq(*physical_device, event.impl().mesh_cq_id()).last_completed_event() >= event.impl().id();
    }
    return event_completed;
}

void Synchronize(
    MeshDevice& device,
    ttsl::optional_reference<MeshCommandQueue> mesh_cq,
    ttsl::Span<const SubDeviceId> sub_device_ids) {
    if (!device.is_initialized()) {
        return;
    }
    if (mesh_cq.has_value()) {
        TT_FATAL(mesh_cq.value().device() == &device, "MeshCommandQueue belongs to a different MeshDevice");
        mesh_cq.value().finish(sub_device_ids);
    } else {
        for (uint8_t cq_id = 0; cq_id < device.num_hw_cqs(); ++cq_id) {
            device.mesh_command_queue(cq_id).finish(sub_device_ids);
        }
    }
}

void Synchronize(MeshDevice* device, std::optional<uint8_t> cq_id, ttsl::Span<const SubDeviceId> sub_device_ids) {
    if (!device->is_initialized()) {
        return;
    }
    if (cq_id.has_value()) {
        Synchronize(*device, device->mesh_command_queue(*cq_id), sub_device_ids);
    } else {
        Synchronize(*device, std::nullopt, sub_device_ids);
    }
}

MeshTraceId BeginTraceCapture(MeshDevice* device, uint8_t cq_id) {
    return device->begin_mesh_trace(device->mesh_command_queue(cq_id));
}

void Finish(MeshCommandQueue& mesh_cq, ttsl::Span<const SubDeviceId> sub_device_ids) {
    mesh_cq.finish(sub_device_ids);
}

bool UsingDistributedEnvironment() { return *(multihost::DistributedContext::get_current_world()->size()) > 1; }

}  // namespace tt::tt_metal::distributed
