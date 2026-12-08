// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/fmt.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt_stl/span.hpp>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "dispatch/dispatch_query_manager.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/sub_device/sub_device_impl.hpp"
#include "tt-metalium/mesh/mesh_device.hpp"
#include "tt_metal/distributed/mesh_command_queue_base.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include <tt_stl/strong_type.hpp>
#include "tt_metal/impl/sub_device/sub_device_manager.hpp"
#include "sub_device/sub_device_manager_tracker.hpp"
#include "tt_metal/impl/allocator/allocator.hpp"

namespace tt::tt_metal {

SubDeviceManagerTracker::SubDeviceManagerTracker(
    IDevice* device, std::unique_ptr<AllocatorImpl>&& global_allocator, ttsl::Span<const SubDevice> sub_devices) :
    device_(device) {
    TT_FATAL(device_ != nullptr, "SubDeviceManagerTracker requires a valid device");
    auto sub_device_manager = std::make_unique<SubDeviceManager>(device, std::move(global_allocator), sub_devices);
    default_sub_device_manager_ = sub_device_manager.get();
    active_sub_device_manager_ = default_sub_device_manager_;
    sub_device_managers_.insert_or_assign(sub_device_manager->id(), std::move(sub_device_manager));
}

SubDeviceManagerTracker::~SubDeviceManagerTracker() {
    active_sub_device_manager_ = nullptr;
    for (auto it = sub_device_managers_.begin(); it != sub_device_managers_.end();) {
        if (it->second.get() == default_sub_device_manager_) {
            ++it;
        } else {
            this->remove_sub_device_manager((it++)->first);
        }
    }
    if (default_sub_device_manager_ != nullptr) {
        this->remove_sub_device_manager(default_sub_device_manager_->id());
    }
    default_sub_device_manager_ = nullptr;
}

SubDeviceManagerId SubDeviceManagerTracker::create_sub_device_manager(
    ttsl::Span<const SubDevice> sub_devices, DeviceAddr local_l1_size) {
    auto sub_device_manager = std::make_unique<SubDeviceManager>(sub_devices, local_l1_size, device_);
    auto sub_device_manager_id = sub_device_manager->id();
    sub_device_managers_.insert_or_assign(sub_device_manager_id, std::move(sub_device_manager));
    return sub_device_manager_id;
}

void SubDeviceManagerTracker::reset_sub_device_state(const std::unique_ptr<SubDeviceManager>& sub_device_manager) {
    auto num_sub_devices = sub_device_manager->num_sub_devices();
    const bool fds_signalling_enabled =
        MetalContext::instance(extract_context_id(device_)).get_dispatch_query_manager().fds_signalling_enabled();
    std::vector<uint32_t> workers_per_sub_device;
    workers_per_sub_device.reserve(num_sub_devices);
    for (uint8_t i = 0; i < num_sub_devices; ++i) {
        const auto sub_device_id = SubDeviceId{i};
        const auto& sub_device = sub_device_manager->sub_device(sub_device_id);
        const uint32_t active_ethernet_core_count =
            sub_device.impl()->cores(HalProgrammableCoreType::ACTIVE_ETH).num_cores();
        if (fds_signalling_enabled) {
            TT_FATAL(
                active_ethernet_core_count == 0,
                "FDS worker signalling does not support ACTIVE_ETH cores in sub-device {}",
                i);
        }
        workers_per_sub_device.push_back(sub_device.impl()->cores(HalProgrammableCoreType::TENSIX).num_cores());
    }
    // Dynamic resolution of device types is unclean and poor design. This will be cleaned up
    // when MeshCommandQueue + HWCommandQueue are unified under the same API
    if (dynamic_cast<distributed::MeshDevice*>(device_)) {
        distributed::MeshDevice* mesh_device = dynamic_cast<distributed::MeshDevice*>(device_);
        // The worker launch message ring buffer and the GO mailboxes are shared by every hardware CQ, so
        // exactly one CQ resets them. That has to be the last CQ: reset_worker_state drains each of the
        // preceding CQs, so by the time the last one runs, no other CQ can still have workers in flight
        // whose GO mailboxes would be remapped out from under them.
        const uint8_t num_hw_cqs = mesh_device->num_hw_cqs();
        for (uint8_t cq_id = 0; cq_id < num_hw_cqs; ++cq_id) {
            mesh_device->impl().mesh_command_queue_base(cq_id).reset_worker_state(
                /*reset_launch_msg_state=*/cq_id + 1 == num_hw_cqs,
                num_sub_devices,
                sub_device_manager->get_core_go_message_mapping(),
                ttsl::Span<const uint32_t>(workers_per_sub_device.data(), workers_per_sub_device.size()));
        }
    } else {
        TT_FATAL(false, "Sub device managers are unsupported with non-mesh devices");
    }
    sub_device_manager->reset_sub_device_stall_group();
}

void SubDeviceManagerTracker::load_sub_device_manager(SubDeviceManagerId sub_device_manager_id) {
    TT_FATAL(
        tt::tt_metal::MetalContext::instance(extract_context_id(device_)).rtoptions().get_fast_dispatch(),
        "Using sub device managers is unsupported with slow dispatch");
    if (active_sub_device_manager_->id() == sub_device_manager_id) {
        return;
    }
    if (active_sub_device_manager_->id() != default_sub_device_manager_->id()) {
        TT_FATAL(
            !active_sub_device_manager_->has_allocations(),
            "Cannot switch sub device managers while sub devices still have local allocations");
    }
    auto sub_device_manager = sub_device_managers_.find(sub_device_manager_id);
    TT_FATAL(sub_device_manager != sub_device_managers_.end(), "Sub device manager does not exist");
    this->reset_sub_device_state(sub_device_manager->second);
    const auto& default_allocator = default_sub_device_manager_->allocator(SubDeviceId{0});
    default_allocator->reset_allocator_size(BufferType::L1);
    // Reserve the full bottom-up span through the shifted sub-device regions:
    // persistent arena occupancy followed by sub-device-local L1.
    const auto bottom_reservation_size = sub_device_manager->second->global_l1_bottom_reservation_size();
    default_allocator->shrink_allocator_size(BufferType::L1, bottom_reservation_size, /*bottom_up=*/true);
    active_sub_device_manager_ = sub_device_manager->second.get();
}

void SubDeviceManagerTracker::clear_loaded_sub_device_manager() {
    this->load_sub_device_manager(default_sub_device_manager_->id());
}

void SubDeviceManagerTracker::remove_sub_device_manager(SubDeviceManagerId sub_device_manager_id) {
    if (active_sub_device_manager_ != nullptr) {
        TT_FATAL(
            sub_device_manager_id != active_sub_device_manager_->id(),
            "Cannot remove active sub device manager {}",
            sub_device_manager_id);
        TT_FATAL(
            sub_device_manager_id != default_sub_device_manager_->id(),
            "Cannot remove default sub device manager {}",
            sub_device_manager_id);
    }
    auto sub_device_manager = sub_device_managers_.find(sub_device_manager_id);
    TT_FATAL(sub_device_manager != sub_device_managers_.end(), "Sub device manager does not exist");
    sub_device_managers_.erase(sub_device_manager);
}

SubDeviceManager* SubDeviceManagerTracker::get_active_sub_device_manager() const { return active_sub_device_manager_; }

SubDeviceManager* SubDeviceManagerTracker::get_default_sub_device_manager() const {
    return default_sub_device_manager_;
}

SubDeviceManager* SubDeviceManagerTracker::find_sub_device_manager(SubDeviceManagerId sub_device_manager_id) const {
    auto sub_device_manager = sub_device_managers_.find(sub_device_manager_id);
    return sub_device_manager == sub_device_managers_.end() ? nullptr : sub_device_manager->second.get();
}

std::size_t SubDeviceManagerTracker::num_traces() const {
    std::size_t count = 0;
    for (const auto& entry : sub_device_managers_) {
        count += entry.second->num_traces();
    }
    return count;
}

DeviceAddr SubDeviceManagerTracker::get_max_trace_high_water_mark() const {
    DeviceAddr max_high_water_mark = 0;
    for (const auto& entry : sub_device_managers_) {
        max_high_water_mark = std::max(max_high_water_mark, entry.second->get_max_trace_high_water_mark());
    }
    return max_high_water_mark;
}

SubDeviceManagerId SubDeviceManagerTracker::get_active_sub_device_manager_id() const {
    return active_sub_device_manager_->id();
}

SubDeviceManagerId SubDeviceManagerTracker::get_default_sub_device_manager_id() const {
    return default_sub_device_manager_->id();
}

std::optional<DeviceAddr> SubDeviceManagerTracker::lowest_occupied_compute_l1_address(
    ttsl::Span<const SubDeviceId> sub_device_ids) const {
    constexpr uint32_t global_bank_id = 0;
    DeviceAddr lowest_addr = std::numeric_limits<DeviceAddr>::max();
    // Global bank id needs to look up a bank from the compute grid (not the storage grid)
    // Since banks are lockstep in an allocator it doesn't matter if the actual core matches or not
    const auto& global_allocator = default_sub_device_manager_->allocator(SubDeviceId{0});
    auto found_addr = global_allocator->get_lowest_occupied_l1_address(global_bank_id);
    if (found_addr.has_value()) {
        lowest_addr = std::min(lowest_addr, *found_addr);
    }
    if (sub_device_ids.empty() && global_allocator->get_config().allocator_mode == AllocatorMode::HYBRID) {
        const auto& compute_cores =
            default_sub_device_manager_->sub_device(SubDeviceId{0}).impl()->cores(HalProgrammableCoreType::TENSIX);
        auto include_per_core_addresses = [&](const AllocatorImpl& allocator) {
            for (const auto& range : compute_cores.ranges()) {
                for (const auto& core : range) {
                    const auto bank_id = allocator.get_bank_ids_from_logical_core(BufferType::L1, core).front();
                    const auto address = allocator.get_lowest_occupied_l1_address(bank_id);
                    lowest_addr = std::min(lowest_addr, address.value_or(lowest_addr));
                }
            }
        };
        // A mesh tracks lockstep allocations itself, but per-core allocations live on its physical devices.
        if (const auto* mesh = dynamic_cast<const distributed::MeshDevice*>(device_)) {
            for (const auto* physical_device : mesh->impl().get_devices()) {
                include_per_core_addresses(*physical_device->allocator_impl());
            }
        } else {
            include_per_core_addresses(*global_allocator);
        }
    }
    // If no sub device ids are specified, check all sub_device ids
    if (sub_device_ids.empty() && default_sub_device_manager_ != active_sub_device_manager_) {
        static_assert(
            std::is_reference_v<
                std::invoke_result_t<decltype(&SubDeviceManager::get_sub_device_ids), SubDeviceManager>>,
            "Getting a span from get_sub_device_ids requires it to be a reference");
        sub_device_ids = ttsl::Span<const SubDeviceId>(active_sub_device_manager_->get_sub_device_ids());
    }
    for (const auto& sub_device_id : sub_device_ids) {
        const auto& allocator = this->get_active_sub_device_manager()->sub_device_allocator(sub_device_id);
        if (allocator) {
            // Having an allocator means there are Tensix cores in this sub-device
            const auto& cores = this->get_active_sub_device_manager()
                                    ->sub_device(sub_device_id)
                                    .impl()
                                    ->cores(HalProgrammableCoreType::TENSIX);
            auto bank_id = allocator->get_bank_ids_from_logical_core(BufferType::L1, cores.ranges()[0].start_coord)[0];
            found_addr = allocator->get_lowest_occupied_l1_address(bank_id);
            if (found_addr.has_value()) {
                lowest_addr = std::min(lowest_addr, *found_addr);
            }
        }
    }
    return lowest_addr == std::numeric_limits<DeviceAddr>::max() ? std::nullopt : std::make_optional(lowest_addr);
}

}  // namespace tt::tt_metal
