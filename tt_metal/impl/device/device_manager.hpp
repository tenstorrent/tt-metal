// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include "device_impl.hpp"
#include "impl/context/metal_env_impl.hpp"

namespace tt::tt_metal {

namespace distributed {
class MeshDevice;
}

namespace experimental {
class DispatchContext;
}  // namespace experimental

class ContextDescriptor;
class FirmwareInitializer;
enum class InitializerKey;

// Initializes and Teardowns device firmware
class DeviceManager {
public:
    ~DeviceManager();
    DeviceManager(MetalEnv& env, MetalContext& ctx);

    bool is_initialized() const { return is_initialized_; }

    void initialize(
        const std::vector<ChipId>& device_ids,
        bool init_profiler,
        bool initialize_fabric_and_dispatch_fw,
        const std::shared_ptr<ContextDescriptor>& descriptor);

    Device* get_active_device(ChipId device_id) const;
    std::vector<Device*> get_all_active_devices() const;
    bool close_device(ChipId device_id);
    std::vector<ChipId> get_all_active_device_ids() const;
    std::unordered_map<ChipId, std::vector<uint32_t>> get_all_command_queue_event_infos() const;
    bool close_devices(const std::vector<Device*>& devices, bool skip_synchronize = false);
    bool is_device_active(ChipId id) const;
    // Records the dispatch mode on the first call and fails if a later call passes a different mode: mixing fast and
    // slow dispatch is prohibited.
    void check_dispatch_mode(bool fast_dispatch);
    // True if dispatch firmware is active on this device pool
    bool is_dispatch_firmware_active() const;
    // A wrapped rank can exit with mesh owners still on the stack.
    void track_mesh_for_rank_exit(std::weak_ptr<distributed::MeshDevice> mesh);
    std::vector<std::weak_ptr<distributed::MeshDevice>> take_meshes_for_rank_exit();

    // Called by the mesh device
    void initialize_profiler();
    void initialize_fabric_and_dispatch_fw();
    // Initialize dispatch firmware (compile + configure device CQs). This may be used by dispatchcontext to
    // re-enable fast dispatch after it was disabled at runtime.
    void initialize_dispatch_firmware(bool force_recreate_topology);
    void reset_dispatch_topology();
    const std::unordered_set<CoreCoord>& get_virtual_dispatch_cores(ChipId dev_id) const;
    const std::unordered_set<CoreCoord>& get_virtual_dispatch_routing_cores(ChipId dev_id) const;

    // Per-chip: mesh RT-profiler init pass finished for this chip (ineligible skip, socket skip, or kernels launched).
    // Cleared when the device is closed via DeviceManager. Used so low-level code can query without MeshDevice.
    bool is_rt_profiler_device_init_complete(ChipId chip_id) const;
    void mark_rt_profiler_device_init_complete(ChipId chip_id);
    void clear_rt_profiler_device_init_complete(ChipId chip_id);

private:
    MetalEnv& env_;
    MetalEnvImpl& env_impl_;
    MetalContext& ctx_;
    uint8_t num_hw_cqs_{};
    size_t l1_small_size_{};
    size_t trace_region_size_{};
    size_t worker_l1_size_{};
    std::vector<uint32_t> l1_bank_remap_;
    bool using_fast_dispatch_ = false;
    // Dispatch mode recorded by check_dispatch_mode: -1 if unset, otherwise 0 (slow) or 1 (fast).
    std::atomic<int8_t> checked_dispatch_mode_{-1};
    bool init_profiler_ = true;
    bool initialize_fabric_and_dispatch_fw_ = false;
    bool is_initialized_ = false;

    mutable std::mutex lock_;
    std::vector<std::unique_ptr<Device>> devices_;

    bool skip_remote_devices_{};
    const std::unordered_set<CoreCoord> empty_container_;

    std::shared_ptr<ContextDescriptor> descriptor_;
    std::map<InitializerKey, std::unique_ptr<FirmwareInitializer>> initializers_;
    std::unordered_set<InitializerKey> init_done_;
    // Determine which CPU cores the worker threads need to be placed on for each device
    std::unordered_map<uint32_t, uint32_t> worker_thread_to_cpu_core_map_;
    std::unordered_map<uint32_t, uint32_t> completion_queue_reader_to_cpu_core_map_;
    std::unordered_set<ChipId> rt_profiler_device_init_complete_;
    std::mutex rank_exit_mutex_;
    std::vector<std::weak_ptr<distributed::MeshDevice>> meshes_for_rank_exit_;

    void init_firmware_on_active_devices();
    void activate_device(ChipId id);

    // Open requested devices, configure fabric, and initialize firmware.
    void open_devices(const std::vector<ChipId>& device_ids);

    void add_devices_to_pool(const std::vector<ChipId>& device_ids);
    Device* get_device(ChipId id) const;

    friend class experimental::DispatchContext;
};

}  // namespace tt::tt_metal
