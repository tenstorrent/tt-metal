// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dispatch_kernel_initializer.hpp"

#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <llrt/tt_cluster.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "common/executor.hpp"
#include "device/firmware/firmware_initializer.hpp"
#include "impl/context/context_descriptor.hpp"
#include "impl/dispatch/dispatch_core_manager.hpp"
#include "device/device_impl.hpp"

#include "dispatch/topology.hpp"

#include "llrt/hal/generated/dev_msgs.hpp"

namespace tt::llrt::internal_ {
void wait_until_cores_done(
    tt::tt_metal::MetalContext& context,
    ChipId device_id,
    int run_state,
    std::unordered_set<tt::tt_metal::CoreCoord>& not_done_phys_cores,
    int timeout_ms);
}  // namespace tt::llrt::internal_

namespace tt::tt_metal {

DispatchKernelInitializer::DispatchKernelInitializer(
    std::shared_ptr<const ContextDescriptor> descriptor,
    dispatch_core_manager& dispatch_core_manager,
    DeviceManager* device_manager,
    const GetControlPlaneFn& get_control_plane,
    const GetDispatchQueryManagerFn& get_dispatch_query_manager,
    const GetReadsDispatchCoresFn& get_reads_dispatch_cores) :
    FirmwareInitializer(std::move(descriptor)),
    dispatch_core_manager_(dispatch_core_manager),
    device_manager_(device_manager),
    get_control_plane_(get_control_plane),
    get_dispatch_query_manager_(get_dispatch_query_manager),
    get_reads_dispatch_cores_(get_reads_dispatch_cores) {
    dispatch_topology_ = std::make_unique<tt::tt_metal::DispatchTopology>(
        *descriptor_,
        dispatch_core_manager_,
        device_manager_,
        get_control_plane_,
        get_dispatch_query_manager_,
        get_reads_dispatch_cores_);
}

void DispatchKernelInitializer::populate_fd_kernels_only(const std::vector<Device*>& devices) {
    if (!using_fast_dispatch() || devices.empty()) {
        return;
    }
    dispatch_topology_->populate_fd_kernels(devices, descriptor_->num_cqs());
}

void DispatchKernelInitializer::init(
    const std::vector<Device*>& devices, [[maybe_unused]] const std::unordered_set<InitializerKey>& init_done) {
    if (!using_fast_dispatch()) {
        return;
    }

    devices_ = devices;

    // Mock and emulated devices run no dispatch firmware (tt-emule's command queue stands in for it)
    if (cluster_.is_mock_or_emulated()) {
        log_info(tt::LogMetal, "Skipping dispatch firmware initialization for mock/emulated devices");
        return;
    }

    // Dispatch requires Fabric, Profiler, and Command Queue
    TT_ASSERT(
        init_done.contains(InitializerKey::Fabric), "Fabric firmware must be initialized before dispatch firmware");
    TT_ASSERT(
        init_done.contains(InitializerKey::Profiler), "Profiler firmware must be initialized before dispatch firmware");
    TT_ASSERT(
        init_done.contains(InitializerKey::CommandQueue),
        "Host-side command queue firmware must be initialized before dispatch firmware");
    compile_dispatch_kernels();
}

void DispatchKernelInitializer::configure() {
    if (!using_fast_dispatch()) {
        return;
    }

    init_device_command_queues();
    initialized_ = true;
}

void DispatchKernelInitializer::teardown(std::unordered_set<InitializerKey>& init_done) {
    // Dispatch is torn down first; no prior teardown order to assert.
    if (!using_fast_dispatch()) {
        init_done.erase(key);
        return;
    }

    // Mock and emulated devices have no dispatch firmware to tear down
    if (cluster_.is_mock_or_emulated()) {
        init_done.erase(key);
        return;
    }

    // After quiesce_for_soft_reset(), dispatch cores are already parked (or timed out) and teardown
    // must not issue any further FD commands or L1 termination writes.
    if (descriptor_->metal_context().skip_hw_teardown_after_quiesce()) {
        devices_.clear();
        initialized_ = false;
        init_done.erase(key);
        return;
    }

    // After a device error the dispatcher is stuck on the failed worker and never runs terminate; the RISC reset
    // in RiscFirmwareInitializer::teardown stops the dispatch cores instead.
    const bool dispatch_live = !descriptor_->metal_context().device_error_detected();
    if (dispatch_live) {
        terminate_command_queues();
    }
    // A dispatch core reports done only once every kernel on it has returned, so the dispatch kernels that exit on
    // a termination signal get it before the wait. Routing kernels carry the CQ kernels' traffic until those exit,
    // so theirs comes after.
    process_termination_signals(FDKernelType::DISPATCH);
    if (dispatch_live) {
        wait_for_dispatch_cores();
    }
    process_termination_signals(FDKernelType::ROUTING);

    devices_.clear();
    initialized_ = false;
    init_done.erase(key);
}

bool DispatchKernelInitializer::is_initialized() const { return initialized_; }

void DispatchKernelInitializer::compile_dispatch_kernels() {
    if (cluster_.is_mock_or_emulated()) {
        return;
    }

    // Generate static args
    for (auto* dev : devices_) {
        if (cluster_.get_associated_mmio_device(dev->id()) != dev->id()) {
            continue;
        }

        auto tunnels_from_mmio = cluster_.get_tunnels_from_mmio_device(dev->id());
        dispatch_topology_->populate_cq_static_args(dev);
        for (const auto& tunnel : tunnels_from_mmio) {
            for (uint32_t ts = tunnel.size() - 1; ts > 0; ts--) {
                uint32_t mmio_controlled_device_id = tunnel[ts];
                auto it = std::find_if(
                    devices_.begin(), devices_.end(), [&](IDevice* d) { return d->id() == mmio_controlled_device_id; });
                if (it != devices_.end()) {
                    dispatch_topology_->populate_cq_static_args(*it);
                }
            }
        }
    }

    // Create command queue programs
    for (auto* dev : devices_) {
        if (cluster_.get_associated_mmio_device(dev->id()) != dev->id()) {
            continue;
        }

        dispatch_topology_->create_cq_program(dev);
        auto tunnels_from_mmio = cluster_.get_tunnels_from_mmio_device(dev->id());
        for (const auto& tunnel : tunnels_from_mmio) {
            for (uint32_t ts = tunnel.size() - 1; ts > 0; ts--) {
                uint32_t mmio_controlled_device_id = tunnel[ts];
                auto it = std::find_if(
                    devices_.begin(), devices_.end(), [&](IDevice* d) { return d->id() == mmio_controlled_device_id; });
                if (it != devices_.end()) {
                    dispatch_topology_->create_cq_program(*it);
                }
            }
        }
    }

    // Compile all programs
    dispatch_topology_->compile_cq_programs();
}

void DispatchKernelInitializer::init_device_command_queues() {
    // Initialize device-side command queues (parallelized per MMIO device).

    if (cluster_.is_mock_or_emulated()) {
        return;
    }

    std::vector<std::shared_future<void>> events;
    events.reserve(devices_.size());
    for (auto* dev : devices_) {
        if (cluster_.get_associated_mmio_device(dev->id()) != dev->id()) {
            continue;
        }
        ChipId mmio_device_id = dev->id();
        events.emplace_back(detail::async([this, dev, mmio_device_id]() {
            auto tunnels_from_mmio = cluster_.get_tunnels_from_mmio_device(mmio_device_id);
            dev->init_command_queue_device_with_topology(dispatch_topology_.get());
            log_debug(tt::LogMetal, "Command Queue initialized on Device {}", dev->id());
            for (const auto& tunnel : tunnels_from_mmio) {
                for (uint32_t ts = tunnel.size() - 1; ts > 0; ts--) {
                    uint32_t mmio_controlled_device_id = tunnel[ts];
                    auto it = std::find_if(devices_.begin(), devices_.end(), [&](IDevice* d) {
                        return d->id() == mmio_controlled_device_id;
                    });
                    if (it != devices_.end()) {
                        (*it)->init_command_queue_device_with_topology(dispatch_topology_.get());
                        log_debug(tt::LogMetal, "Command Queue initialized on Device {}", (*it)->id());
                    }
                }
            }
        }));
    }
    for (const auto& event : events) {
        event.get();
    }
}

void DispatchKernelInitializer::terminate_command_queues() {
    for (auto* dev : devices_) {
        auto* device = dynamic_cast<Device*>(dev);
        TT_ASSERT(device != nullptr, "Expected concrete Device but got different IDevice subclass");
        for (int cq_id = 0; cq_id < device->num_hw_cqs(); cq_id++) {
            auto& cq = device->command_queue(cq_id);
            cq.terminate();
        }
    }
}

const std::unordered_set<CoreCoord>& DispatchKernelInitializer::get_virtual_dispatch_cores(ChipId dev_id) const {
    return dispatch_topology_->get_virtual_dispatch_cores(dev_id);
}

const std::unordered_set<CoreCoord>& DispatchKernelInitializer::get_virtual_dispatch_routing_cores(
    ChipId dev_id) const {
    return dispatch_topology_->get_virtual_dispatch_routing_cores(dev_id);
}

void DispatchKernelInitializer::wait_for_dispatch_cores() const {
    for (auto* dev : devices_) {
        if (!dev->is_mmio_capable()) {
            continue;
        }

        auto dispatch_cores = get_virtual_dispatch_cores(dev->id());
        // Wrap in try-catch so that device close continues even if dispatch cores fail or timeout.
        // This allows the device handles to be properly released, enabling subsequent
        // device opens and tt-smi resets to succeed.
        try {
            const auto teardown_timeout_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(rtoptions_.get_timeout_duration_for_operations())
                    .count();
            tt::llrt::internal_::wait_until_cores_done(
                descriptor_->metal_context(),
                dev->id(),
                dev_msgs::RUN_MSG_GO,
                dispatch_cores,
                static_cast<int>(teardown_timeout_ms));
        } catch (const std::exception& e) {
            log_warning(
                LogMetal,
                "Device {}: Exception waiting for dispatch cores to finish during teardown. "
                "Continuing with cleanup. Error: {}",
                dev->id(),
                e.what());
        }
    }
}

void DispatchKernelInitializer::process_termination_signals(FDKernelType kernel_type) const {
    for (auto* dev : devices_) {
        const auto& info = dispatch_topology_->get_registered_termination_cores(dev->id(), kernel_type);
        for (const auto& core_to_terminate : info) {
            std::vector<uint32_t> val{core_to_terminate.val};
            detail::WriteToDeviceL1(
                dev, core_to_terminate.logical_core, core_to_terminate.address, val, core_to_terminate.core_type);
        }
        cluster_.l1_barrier(dev->id());
    }
}

bool DispatchKernelInitializer::using_fast_dispatch() const { return rtoptions_.get_fast_dispatch(); }

}  // namespace tt::tt_metal
