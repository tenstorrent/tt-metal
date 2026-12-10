// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/device_quiesce.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/driver_atomics.hpp>

#include "api/internal/service/service_core_manager.hpp"
#include "context/metal_context.hpp"
#include "device/device_impl.hpp"
#include "device/device_manager.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "fabric/fabric_host_utils.hpp"
#include "impl/dispatch/dispatch_engine_cores.hpp"
#include "llrt/hal.hpp"
#include "llrt/hal/generated/dev_msgs.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::experimental {
namespace {

struct QuiesceCoreTarget {
    ChipId chip_id = 0;
    CoreCoord virtual_core{0, 0};
    HalProgrammableCoreType prog_type = HalProgrammableCoreType::TENSIX;
};

dev_msgs::quiesce_msg_t read_quiesce_slot(MetalContext& ctx, const QuiesceCoreTarget& target) {
    const uint64_t addr = ctx.hal().get_dev_addr(target.prog_type, HalL1MemAddrType::QUIESCE);
    auto msg = ctx.hal().get_dev_msgs_factory(target.prog_type).create<dev_msgs::quiesce_msg_t>();
    ctx.get_cluster().read_core(msg.data(), msg.size(), tt_cxy_pair(target.chip_id, target.virtual_core), addr);
    return msg;
}

void write_quiesce_control(MetalContext& ctx, const QuiesceCoreTarget& target, uint32_t control_val) {
    const auto factory = ctx.hal().get_dev_msgs_factory(target.prog_type);
    const uint64_t base_addr = ctx.hal().get_dev_addr(target.prog_type, HalL1MemAddrType::QUIESCE);
    const uint64_t ctrl_addr =
        base_addr + factory.offset_of<dev_msgs::quiesce_msg_t>(dev_msgs::quiesce_msg_t::Field::control);
    ctx.get_cluster().write_core(
        &control_val, sizeof(control_val), tt_cxy_pair(target.chip_id, target.virtual_core), ctrl_addr);
    tt_driver_atomics::sfence();
}

bool poll_until_all_quiesced(
    MetalContext& ctx,
    const std::vector<QuiesceCoreTarget>& targets,
    std::optional<std::chrono::steady_clock::time_point> deadline,
    std::vector<QuiesceCoreDiagnostic>& out_unquiesced) {
    out_unquiesced.clear();
    if (targets.empty()) {
        return true;
    }

    std::vector<uint8_t> done(targets.size(), 0);
    size_t remaining = targets.size();

    std::vector<ChipId> distinct_chips;
    distinct_chips.reserve(targets.size());
    for (const auto& t : targets) {
        if (std::find(distinct_chips.begin(), distinct_chips.end(), t.chip_id) == distinct_chips.end()) {
            distinct_chips.push_back(t.chip_id);
        }
    }

    while (remaining > 0) {
        for (ChipId chip_id : distinct_chips) {
            ctx.get_cluster().advance_device_execution(chip_id);
        }

        for (size_t i = 0; i < targets.size(); ++i) {
            if (done[i]) {
                continue;
            }
            auto msg = read_quiesce_slot(ctx, targets[i]);
            if (msg.view().status() == dev_msgs::QUIESCE_STATUS_QUIESCED) {
                done[i] = 1;
                --remaining;
            }
        }

        if (remaining == 0) {
            return true;
        }

        if (deadline.has_value() && std::chrono::steady_clock::now() >= *deadline) {
            for (ChipId chip_id : distinct_chips) {
                ctx.get_cluster().advance_device_execution(chip_id);
            }
            for (size_t i = 0; i < targets.size(); ++i) {
                if (done[i]) {
                    continue;
                }
                auto msg = read_quiesce_slot(ctx, targets[i]);
                if (msg.view().status() == dev_msgs::QUIESCE_STATUS_QUIESCED) {
                    done[i] = 1;
                    --remaining;
                } else {
                    out_unquiesced.push_back(QuiesceCoreDiagnostic{
                        .chip_id = targets[i].chip_id,
                        .virtual_core = targets[i].virtual_core,
                        .core_type = targets[i].prog_type,
                        .raw_status = msg.view().status(),
                        .control = msg.view().control(),
                    });
                }
            }
            return out_unquiesced.empty();
        }
    }
    return true;
}

std::chrono::milliseconds elapsed_since(std::chrono::steady_clock::time_point start_time) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_time);
}

void quarantine_memory_pins_until_exit(std::vector<MemoryPin>& pins) {
    if (pins.empty()) {
        return;
    }
    static std::mutex quarantine_mutex;
    static auto* quarantined_pins = new std::vector<MemoryPin>();
    std::lock_guard<std::mutex> lock(quarantine_mutex);
    quarantined_pins->insert(
        quarantined_pins->end(), std::make_move_iterator(pins.begin()), std::make_move_iterator(pins.end()));
    pins.clear();
}

}  // namespace

QuiesceResult quiesce_for_soft_reset(distributed::MeshDevice& mesh_device, const QuiesceOptions& options) {
    const auto start_time = std::chrono::steady_clock::now();

    TT_FATAL(mesh_device.is_initialized(), "quiesce_for_soft_reset() requires an initialized MeshDevice.");
    const auto& parent_mesh = mesh_device.get_parent_mesh();
    const bool owns_all_open_devices =
        mesh_device.is_parent_mesh() ||
        (!parent_mesh->is_initialized() && parent_mesh->num_devices() == mesh_device.num_devices());
    TT_FATAL(
        owns_all_open_devices,
        "quiesce_for_soft_reset() must be called on the root MeshDevice owning all open devices in its context "
        "(e.g., from open_mesh_device / open_unit_mesh, not a carved submesh or partial unit-mesh group).");
    TT_FATAL(
        mesh_device.get_submeshes().empty(),
        "quiesce_for_soft_reset() cannot run while child submeshes are still alive; close and release all submeshes "
        "first.");
    TT_FATAL(
        mesh_device.arch() == tt::ARCH::QUASAR,
        "quiesce_for_soft_reset() is only supported on Quasar AI-IP targets (got arch {}).",
        enchantum::to_string(mesh_device.arch()));

    auto& mesh_impl = mesh_device.impl();
    auto& ctx = mesh_impl.metal_context();
    auto& cluster = ctx.get_cluster();
    const auto target_type = cluster.get_target_device_type();
    TT_FATAL(
        target_type != tt::TargetDevice::Mock && target_type != tt::TargetDevice::Emule,
        "quiesce_for_soft_reset() requires Silicon or Simulator target (Mock and Emule do not run RISC-V firmware "
        "quiesce loops).");
    TT_FATAL(
        !options.timeout.has_value() || options.timeout->count() > 0,
        "quiesce_for_soft_reset() requires a positive timeout when specified (got {} ms).",
        options.timeout->count());
    TT_FATAL(
        !tt::tt_fabric::is_tt_fabric_config(ctx.get_fabric_config()),
        "quiesce_for_soft_reset() does not support TT-Fabric: chips are quiesced independently, so a cross-chip "
        "collective could be cut on one chip but not its peer.");
    TT_FATAL(
        !mesh_impl.has_active_tensor_prefetcher(),
        "quiesce_for_soft_reset() cannot run while an experimental DRISC TensorPrefetcher is active; call "
        "StopTensorPrefetcher() first.");

    const auto local_devices = mesh_impl.get_devices();
    const auto active_devices = ctx.device_manager()->get_all_active_devices();
    const bool covers_all_active_devices =
        active_devices.size() == local_devices.size() &&
        std::all_of(active_devices.begin(), active_devices.end(), [&local_devices](const auto* active) {
            return std::find(local_devices.begin(), local_devices.end(), active) != local_devices.end();
        });
    TT_FATAL(
        covers_all_active_devices,
        "quiesce_for_soft_reset() requires ownership of all active devices in its context "
        "(mesh owns {} local device(s), context has {} active device(s)).",
        local_devices.size(),
        active_devices.size());
    for (auto* dev : local_devices) {
        TT_FATAL(
            ctx.get_service_core_manager().claimed_cores(dev->id()).empty(),
            "quiesce_for_soft_reset() cannot run while persistent ServiceCoreManager cores are claimed on device {}; "
            "stop and release service cores first.",
            dev->id());
    }

    const std::optional<std::chrono::steady_clock::time_point> deadline =
        options.timeout.has_value()
            ? std::optional<std::chrono::steady_clock::time_point>(start_time + *options.timeout)
            : std::nullopt;

    // Drain any in-flight host dispatch tasks and prevent new submissions during quiesce.
    mesh_device.wait_for_thread_pool();
    auto api_lock = mesh_impl.acquire_api_unique_lock();
    mesh_device.wait_for_thread_pool();

    // Stop FDMeshCommandQueue completion-queue reader threads before Phase 1 so host never issues
    // late send_completion_queue_read_ptr() MMIO writes after dispatch parks. Safe against full CQ
    // deadlock because cq_dispatch sinks D2H writes once quiesce_msg_t.control is non-zero.
    // Hold any pending read MemoryPins until quiesce succeeds (or quarantine them on timeout) so
    // dropping a pin cannot invoke PinnedMemoryCache::release() / EventSynchronize() against a
    // stopped reader thread or unmap DMA pages before hardware stops.
    std::vector<MemoryPin> deferred_memory_pins = mesh_impl.stop_command_queue_readers_for_quiesce();

    std::unordered_set<tt_cxy_pair> parked_cores;
    std::vector<QuiesceCoreTarget> phase1_targets;
    if (ctx.device_manager()->is_dispatch_firmware_active()) {
        for (auto* dev : local_devices) {
            if (!dev->is_mmio_capable()) {
                continue;
            }
            for (const auto& virtual_core : ctx.device_manager()->get_virtual_dispatch_cores(dev->id())) {
                const tt_cxy_pair cxy(dev->id(), virtual_core);
                if (parked_cores.insert(cxy).second) {
                    phase1_targets.push_back(QuiesceCoreTarget{
                        .chip_id = dev->id(),
                        .virtual_core = virtual_core,
                        .prog_type = dev->get_programmable_core_type(virtual_core),
                    });
                }
            }
        }
    }

    std::vector<QuiesceCoreTarget> phase2_targets;
    for (auto* dev : local_devices) {
        const auto& soc_desc = cluster.get_soc_desc(dev->id());
        const CoreCoord worker_grid = soc_desc.get_grid_size(CoreType::TENSIX);
        for (uint32_t y = 0; y < worker_grid.y; ++y) {
            for (uint32_t x = 0; x < worker_grid.x; ++x) {
                const CoreCoord virtual_worker = cluster.get_virtual_coordinate_from_logical_coordinates(
                    dev->id(), CoreCoord(x, y), CoreType::WORKER);
                if (parked_cores.insert(tt_cxy_pair(dev->id(), virtual_worker)).second) {
                    phase2_targets.push_back(QuiesceCoreTarget{
                        .chip_id = dev->id(),
                        .virtual_core = virtual_worker,
                        .prog_type = HalProgrammableCoreType::TENSIX,
                    });
                }
            }
        }

        if (ctx.hal().has_programmable_core_type(HalProgrammableCoreType::DISPATCH) &&
            !ctx.rtoptions().get_use_quasar_tensix_dispatch_cores() && soc_desc.get_num_dispatch_engine_cores() > 0) {
            for (const CoreCoord& logical_dispatch_core :
                 detail::get_quasar_soc_dispatch_engine_logical_cores(soc_desc)) {
                const CoreCoord virtual_dispatch = cluster.get_virtual_coordinate_from_logical_coordinates(
                    dev->id(), logical_dispatch_core, CoreType::DISPATCH);
                if (parked_cores.insert(tt_cxy_pair(dev->id(), virtual_dispatch)).second) {
                    phase2_targets.push_back(QuiesceCoreTarget{
                        .chip_id = dev->id(),
                        .virtual_core = virtual_dispatch,
                        .prog_type = HalProgrammableCoreType::DISPATCH,
                    });
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 1: Drain & park Fast Dispatch cores at a clean op boundary
    // -------------------------------------------------------------------------
    if (!phase1_targets.empty()) {
        // Release worker debug backpressure (DEVICE_PRINT / device profiler buffer full waits)
        // before waiting for dispatch to drain in-flight workers, without parking workers yet so
        // any program already dispatched still finishes and acks cleanly.
        for (const auto& target : phase2_targets) {
            if (target.prog_type == HalProgrammableCoreType::TENSIX) {
                write_quiesce_control(ctx, target, dev_msgs::QUIESCE_CTRL_DRAIN_DEBUG);
            }
        }

        // Each CQ on each chip stops independently at its next program boundary.
        for (const auto& target : phase1_targets) {
            write_quiesce_control(ctx, target, dev_msgs::QUIESCE_CTRL_NEXT_OP);
        }

        std::vector<QuiesceCoreDiagnostic> unquiesced;
        if (!poll_until_all_quiesced(ctx, phase1_targets, deadline, unquiesced)) {
            ctx.set_quiesce_context_state(MetalContext::QuiesceContextState::QuiesceTimedOut);
            quarantine_memory_pins_until_exit(deferred_memory_pins);
            mesh_impl.abandon_profilers_for_quiesce(/*keep_dma_pinned=*/true);
            ctx.detach_debug_servers_for_quiesce();
            log_warning(
                tt::LogMetal,
                "quiesce_for_soft_reset() timed out in Phase 1 (dispatch drain) with {} unquiesced core(s).",
                unquiesced.size());
            return QuiesceResult{
                .status = QuiesceStatus::TimedOutInDispatch,
                .elapsed = elapsed_since(start_time),
                .unquiesced_cores = std::move(unquiesced),
            };
        }
    }

    // -------------------------------------------------------------------------
    // Phase 1.5: Shut down RT/streaming profilers
    // -------------------------------------------------------------------------
    mesh_impl.shutdown_profilers_for_quiesce();

    // -------------------------------------------------------------------------
    // Phase 2: Park all TENSIX workers + any remaining booted DISPATCH tiles
    // -------------------------------------------------------------------------
    for (const auto& target : phase2_targets) {
        write_quiesce_control(ctx, target, dev_msgs::QUIESCE_CTRL_NEXT_OP);
    }

    // Detach DPrintServer, WatcherServer, and profiler dump thread *after* worker quiesce_msg_t.control
    // is set (so device_print_quiesce_requested() is already true on workers) and *before* Phase 2
    // polling finishes so zero host background threads touch NOC2AXI once Quiesced is returned.
    ctx.detach_debug_servers_for_quiesce();

    std::vector<QuiesceCoreDiagnostic> unquiesced_workers;
    if (!poll_until_all_quiesced(ctx, phase2_targets, deadline, unquiesced_workers)) {
        ctx.set_quiesce_context_state(MetalContext::QuiesceContextState::QuiesceTimedOut);
        quarantine_memory_pins_until_exit(deferred_memory_pins);
        log_warning(
            tt::LogMetal,
            "quiesce_for_soft_reset() timed out in Phase 2 (worker drain/park) with {} unquiesced core(s).",
            unquiesced_workers.size());
        return QuiesceResult{
            .status = QuiesceStatus::TimedOutInWorkers,
            .elapsed = elapsed_since(start_time),
            .unquiesced_cores = std::move(unquiesced_workers),
        };
    }

    // Final non-posted read_core() calls above already observed QUIESCE_STATUS_QUIESCED on every core.
    // Issue a host memory fence without calling cluster.l1_barrier() (which would issue new NOC2AXI writes).
    tt_driver_atomics::mfence();

    // Mark MetalContext quiesced so PinnedMemory barrier events retire cleanly without EventSynchronize
    // and MeshDevice::close() / process-exit teardowns emit zero MMIO/NOC2AXI transactions, then release
    // deferred read MemoryPins and close MeshDevice host state inline.
    ctx.set_quiesce_context_state(MetalContext::QuiesceContextState::QuiescedForSoftReset);
    api_lock.unlock();
    deferred_memory_pins.clear();
    mesh_device.close();

    return QuiesceResult{
        .status = QuiesceStatus::Quiesced,
        .elapsed = elapsed_since(start_time),
        .unquiesced_cores = {},
    };
}

}  // namespace tt::tt_metal::experimental
