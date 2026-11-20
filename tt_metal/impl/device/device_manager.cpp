// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "device_manager.hpp"

#include <numa.h>
#include <pthread.h>
#include <tracy/Tracy.hpp>
#include <unistd.h>  // Warning Linux Only, needed for _SC_NPROCESSORS_ONLN

#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include "context/metal_env_accessor.hpp"
#include "dispatch/dispatch_query_manager.hpp"
#include "impl/debug/dprint_server.hpp"
#include "fabric/fabric_host_utils.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/profiler/host_capture.hpp"
#include "impl/context/context_descriptor.hpp"
#include "firmware/command_queue_initializer.hpp"
#include "firmware/profiler_initializer.hpp"
#include "firmware/fabric_firmware_initializer.hpp"
#include "firmware/dispatch_kernel_initializer.hpp"
#include "impl/streaming_profiler/sync/link_sync.hpp"
#include "impl/streaming_profiler/sync/tile_sync.hpp"

#include <experimental/fabric/control_plane.hpp>
#include <experimental/fabric/fabric_types.hpp>
#include <experimental/fabric/fabric.hpp>

#include "dispatch/dispatch_settings.hpp"
#include "dispatch/topology.hpp"
#include "dispatch/system_memory_manager.hpp"

#include <tt-metalium/mesh/legacy/device.hpp>
#include "device_impl.hpp"

using namespace tt::tt_metal;

namespace tt {

namespace device_cpu_allocator {
std::unordered_map<int, std::vector<uint32_t>> get_cpu_cores_per_numa_node(std::unordered_set<uint32_t>& free_cores) {
    std::unordered_map<int, std::vector<uint32_t>> cpu_cores_per_numa_node = {};
    if (numa_available() != -1) {
        // Host has NUMA enabled. Group CPU IDs by the NUMA nodes they belong to.
        for (int cpu = 0; cpu < numa_num_configured_cpus(); ++cpu) {
            int node = numa_node_of_cpu(cpu);
            if (!cpu_cores_per_numa_node.contains(node)) {
                cpu_cores_per_numa_node.insert({node, {}});
            }
            free_cores.insert(cpu);
            cpu_cores_per_numa_node.at(node).push_back(cpu);
        }
    } else {
        // Host does not have NUMA. Place all CPU Ids under a single node (0).
        log_warning(tt::LogMetal, "Host does not use NUMA. May see reduced performance.");
        for (int cpu = 0; cpu < sysconf(_SC_NPROCESSORS_ONLN); ++cpu) {
            free_cores.insert(cpu);
        }
    }
    return cpu_cores_per_numa_node;
}

std::pair<int, int> get_cpu_cores_for_dispatch_threads(
    ContextId context_id,
    int mmio_controlled_device_id,
    const std::unordered_map<int, std::vector<uint32_t>>& cpu_cores_per_numa_node,
    std::unordered_set<uint32_t>& free_cores,
    uint32_t num_devices,
    bool use_separate_procs) {
    int core_assigned_to_device_worker_thread = 0;
    int core_assigned_to_device_completion_queue_reader = 0;
    uint32_t num_online_processors = sysconf(_SC_NPROCESSORS_ONLN);
    // Get NUMA node that the current device is mapped to through UMD
    int numa_node_for_device = tt::tt_metal::MetalContext::instance(context_id)
                                   .get_cluster()
                                   .get_numa_node_for_device(mmio_controlled_device_id);

    if (numa_available() != -1 and cpu_cores_per_numa_node.contains(numa_node_for_device)) {
        // NUMA node reported by UMD exists on host. Choose a core on this numa-node using round robin policy
        const auto& cpu_core_for_numa_node = cpu_cores_per_numa_node.at(numa_node_for_device);
        int num_cores_in_numa_node = cpu_core_for_numa_node.size();
        core_assigned_to_device_worker_thread =
            cpu_core_for_numa_node.at(mmio_controlled_device_id % num_cores_in_numa_node);
        if (use_separate_procs) {
            core_assigned_to_device_completion_queue_reader =
                cpu_core_for_numa_node.at((mmio_controlled_device_id + num_devices) % num_cores_in_numa_node);
        } else {
            core_assigned_to_device_completion_queue_reader = core_assigned_to_device_worker_thread;
        }
    } else {
        // NUMA node reported by UMD does not exist on host. Use round-robin binding policy for this worker thread.
        log_warning(
            tt::LogMetal,
            "NUMA node {} for device {} does not exist on host or NUMA is not available.",
            numa_node_for_device,
            mmio_controlled_device_id);
        core_assigned_to_device_worker_thread = mmio_controlled_device_id % num_online_processors;
        if (use_separate_procs) {
            core_assigned_to_device_completion_queue_reader =
                (mmio_controlled_device_id + num_devices) % num_online_processors;
        } else {
            core_assigned_to_device_completion_queue_reader = core_assigned_to_device_worker_thread;
        }
    }

    free_cores.erase(core_assigned_to_device_worker_thread);
    if (use_separate_procs) {
        free_cores.erase(core_assigned_to_device_completion_queue_reader);
    }
    return std::make_pair(core_assigned_to_device_worker_thread, core_assigned_to_device_completion_queue_reader);
}

void bind_current_thread_to_free_cores(const std::unordered_set<uint32_t>& free_cores) {
    cpu_set_t cpuset;
    pthread_t current_thread = pthread_self();
    CPU_ZERO(&cpuset);

    for (const auto& free_core : free_cores) {
        CPU_SET(free_core, &cpuset);
    }
    int rc = pthread_setaffinity_np(current_thread, sizeof(cpu_set_t), &cpuset);
    if (rc) {
        log_warning(
            tt::LogMetal,
            "Unable to bind main thread to free CPU cores. May see performance degradation. Error Code: {}",
            rc);
    }
}

std::unordered_map<uint32_t, uint32_t> get_device_id_to_core_map(
    ContextId context_id,
    const uint8_t num_hw_cqs,
    std::unordered_map<uint32_t, uint32_t>& completion_queue_reader_to_cpu_core_map) {
    const auto chip_ids = tt::tt_metal::MetalContext::instance(context_id).get_cluster().all_chip_ids();
    std::vector<ChipId> device_ids;
    device_ids.reserve(chip_ids.size());
    for (ChipId device_id : chip_ids) {
        device_ids.emplace_back(device_id);
    }
    bool use_numa_node_based_thread_binding =
        tt::tt_metal::MetalContext::instance(context_id).rtoptions().get_numa_based_affinity();
    std::unordered_set<uint32_t> free_cores = {};
    uint32_t num_online_processors = sysconf(_SC_NPROCESSORS_ONLN);
    constexpr uint32_t max_num_procs_per_device = 2;
    // When using multiple command queues, assign separate CPU cores to worker and completion queue reader threads,
    // if enough processors exist on host. At least one core is given to the main thread.
    bool separate_procs_for_worker_and_reader =
        (num_hw_cqs > 1) && (max_num_procs_per_device * device_ids.size() <= num_online_processors - 1);
    std::unordered_map<uint32_t, uint32_t> worker_thread_to_cpu_core_map = {};
    if (use_numa_node_based_thread_binding) {
        auto cpu_cores_per_numa_node = device_cpu_allocator::get_cpu_cores_per_numa_node(free_cores);
        for (const auto& device_id : device_ids) {
            auto [worker_thread_core, completion_queue_reader_core] =
                device_cpu_allocator::get_cpu_cores_for_dispatch_threads(
                    context_id,
                    device_id,
                    cpu_cores_per_numa_node,
                    free_cores,
                    device_ids.size(),
                    separate_procs_for_worker_and_reader);
            worker_thread_to_cpu_core_map.insert({device_id, worker_thread_core});
            completion_queue_reader_to_cpu_core_map.insert({device_id, completion_queue_reader_core});
        }
    } else {
        // Round Robin CPU assignment for worker and completion queue reader threads
        for (const auto& device_id : device_ids) {
            uint32_t worker_thread_proc = device_id % num_online_processors;
            worker_thread_to_cpu_core_map.insert({device_id, worker_thread_proc});
            if (separate_procs_for_worker_and_reader) {
                uint32_t completion_queue_reader_proc = (device_id + device_ids.size()) % num_online_processors;
                completion_queue_reader_to_cpu_core_map.insert({device_id, completion_queue_reader_proc});
            } else {
                completion_queue_reader_to_cpu_core_map.insert({device_id, worker_thread_proc});
            }
        }
    }

    if (use_numa_node_based_thread_binding) {
        // Bind main thread to cores not being used by workers
        bind_current_thread_to_free_cores(free_cores);
    }

    return worker_thread_to_cpu_core_map;
}
}  // namespace device_cpu_allocator

namespace tt_metal {

void DeviceManager::initialize(
    const std::vector<ChipId>& device_ids,
    bool init_profiler,
    bool initialize_fabric_and_dispatch_fw,
    const std::shared_ptr<ContextDescriptor>& descriptor) {
    ZoneScoped;
    log_debug(tt::LogMetal, "DeviceManager initialize");

    descriptor_ = descriptor;
    num_hw_cqs_ = descriptor_->num_cqs();
    l1_small_size_ = descriptor_->l1_small_size();
    trace_region_size_ = descriptor_->trace_region_size();
    worker_l1_size_ = descriptor_->worker_l1_size();
    using_fast_dispatch_ = MetalEnvAccessor(env_).impl().get_rtoptions().get_fast_dispatch();
    init_profiler_ = init_profiler;
    initialize_fabric_and_dispatch_fw_ = initialize_fabric_and_dispatch_fw;

    worker_thread_to_cpu_core_map_ = device_cpu_allocator::get_device_id_to_core_map(
        this->ctx_.get_context_id(), num_hw_cqs_, completion_queue_reader_to_cpu_core_map_);

    l1_bank_remap_.assign(descriptor_->l1_bank_remap().begin(), descriptor_->l1_bank_remap().end());

    open_devices(device_ids);
    is_initialized_ = true;
}

void DeviceManager::open_devices(const std::vector<ChipId>& device_ids) {
    std::vector<ChipId> device_ids_to_open = device_ids;
    // Never skip for TG Cluster
    bool is_galaxy = ctx_.get_cluster().is_galaxy_cluster();
    bool skip = !is_galaxy;
    bool any_remote_devices = false;

    // Fabric requires all devices to be open even though dispatch
    // TODO: https://github.com/tenstorrent/tt-metal/issues/24413
    if (using_fast_dispatch_) {
        // Check if fabric needs to be enabled (any remote devices).
        // Note, all devices must be open to use fabric. This check will happen in add_devices_to_pool.
        for (auto dev_id : device_ids_to_open) {
            any_remote_devices = ctx_.get_cluster().get_associated_mmio_device(dev_id) != dev_id;
            if (any_remote_devices) {
                break;
            }
        }
        // Must launch for TG
        any_remote_devices |= is_galaxy;

        // Must open all devices in cluster to use fabric
        if (any_remote_devices) {
            device_ids_to_open.clear();
            for (int id = 0; id < env_impl_.get_cluster().number_of_devices(); ++id) {
                device_ids_to_open.push_back(id);
            }
        }
    }

    std::vector<ChipId> target_mmio_ids;
    target_mmio_ids.reserve(device_ids_to_open.size());
    for (const auto& device_id : device_ids_to_open) {
        TT_FATAL(
            ctx_.get_cluster().all_chip_ids().contains(device_id),
            "Device index {} out of range. There are {} devices available.",
            device_id,
            ctx_.get_cluster().number_of_devices());
        const auto& mmio_device_id = ctx_.get_cluster().get_associated_mmio_device(device_id);
        if (std::find(target_mmio_ids.begin(), target_mmio_ids.end(), mmio_device_id) == target_mmio_ids.end()) {
            target_mmio_ids.push_back(mmio_device_id);
        }
        skip &= (device_id == mmio_device_id);
    }
    if (target_mmio_ids.size() != ctx_.get_cluster().number_of_pci_devices()) {
        log_warning(
            tt::LogMetal,
            "Opening subset of mmio devices slows down UMD read/write to remote chips. If opening more devices, "
            "consider using distributed::MeshDevice::create_unit_meshes().");
    }

    // Need to reserve eth cores for fabric before we initialize individual devices to maintain consistent state
    // while initializing default sub device state.
    // This call will be a no-op if fabric is disabled.
    // May be called again below
    env_impl_.initialize_fabric_config();

    // Mock devices don't support fabric operations
    bool is_mock = env_impl_.get_cluster().is_mock_or_emulated();
    if (any_remote_devices && !is_mock) {
        auto fabric_config = ctx_.get_fabric_config();
        if (fabric_config == tt::tt_fabric::FabricConfig::DISABLED) {
            // Keeps an already-published system mesh. set_fabric_config would drop it.
            env_impl_.enable_fabric_for_dispatch();
            fabric_config = tt::tt_fabric::FabricConfig::FABRIC_1D;
            log_info(
                tt::LogMetal,
                "Enabling {} only for dispatch. If your workload requires fabric, please set the fabric config "
                "accordingly.",
                fabric_config);
        } else {
            // configure_fabric normalizes an unset plane count to every available plane, so a configured fabric
            // already has at least one. Re-applying the config here with num_routing_planes=1 would, when the user
            // asked for exactly one plane, reset the tensix/UDM/router settings and invalidate the system mesh.
            TT_FATAL(
                env_impl_.get_num_fabric_active_routing_planes() > 0,
                "Fabric is enabled for dispatch but no routing planes are active");
        }
        MetalEnvAccessor(descriptor_->env()).impl().fabric_reliability_mode_ =
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE;
        log_info(tt::LogMetal, "Dispatch on {} with {} Command Queues\n", fabric_config, num_hw_cqs_);
    }

    skip_remote_devices_ = skip;
    add_devices_to_pool(device_ids_to_open);

    // Initialize fabric tensix datamover config after devices are added to the pool
    ctx_.initialize_fabric_tensix_datamover_config();

    init_firmware_on_active_devices();
}

void DeviceManager::activate_device(ChipId id) {
    TT_FATAL(
        env_impl_.get_cluster().all_chip_ids().contains(id),
        "Device index {} out of range. There are {} devices available.",
        id,
        env_impl_.get_cluster().number_of_devices());
    const std::lock_guard<std::mutex> lock(lock_);
    if (this->devices_.size() < id + 1) {
        this->devices_.reserve(id + 1);
    }
    auto* device = get_device(id);
    if (!device) {
        log_debug(tt::LogMetal, "DeviceManager new device {}", id);
        // For mock devices, these maps may not be populated, use defaults
        int worker_core_thread_core =
            this->worker_thread_to_cpu_core_map_.contains(id) ? this->worker_thread_to_cpu_core_map_.at(id) : -1;
        int completion_queue_reader_core = this->completion_queue_reader_to_cpu_core_map_.contains(id)
                                               ? this->completion_queue_reader_to_cpu_core_map_.at(id)
                                               : -1;
        device = new Device(
            &this->env_,
            &this->ctx_,
            id,
            this->num_hw_cqs_,
            this->l1_small_size_,
            this->trace_region_size_,
            this->l1_bank_remap_,
            false,
            worker_core_thread_core,
            completion_queue_reader_core,
            this->worker_l1_size_);
        devices_.emplace_back(std::unique_ptr<Device>(device));
    } else {
        log_debug(tt::LogMetal, "DeviceManager re-initialize device {}", id);
        if (not device->is_initialized()) {
            device->initialize(
                this->num_hw_cqs_,
                this->l1_small_size_,
                this->trace_region_size_,
                this->worker_l1_size_,
                this->l1_bank_remap_);
        } else {
            TT_THROW("Cannot re-initialize device {}, must first call close()", id);
        }
    }
}

bool DeviceManager::is_device_active(ChipId id) const {
    auto* device = this->get_device(id);
    if (!device) {
        return false;
    }

    return device->is_initialized();
}

void DeviceManager::check_dispatch_mode(bool fast_dispatch) {
    const int8_t mode = fast_dispatch ? 1 : 0;
    int8_t recorded = -1;
    if (!checked_dispatch_mode_.compare_exchange_strong(recorded, mode)) {
        TT_FATAL(recorded == mode, "Mixing fast and slow dispatch is prohibited!");
    }
}

Device* DeviceManager::get_device(ChipId id) const {
    auto it = std::find_if(devices_.begin(), devices_.end(), [&id](const auto& device) { return device->id() == id; });
    if (it == devices_.end()) {
        return nullptr;
    }

    return it->get();
}

void DeviceManager::add_devices_to_pool(const std::vector<ChipId>& device_ids) {
    std::set<ChipId> devices_to_activate;

    if (this->skip_remote_devices_) {
        for (const auto& device_id : device_ids) {
            const auto& mmio_device_id = env_impl_.get_cluster().get_associated_mmio_device(device_id);
            TT_ASSERT(device_id == mmio_device_id, "Skipping remote devices is only available for mmio devices");
            devices_to_activate.insert(device_id);
        }
    } else {
        for (const auto& device_id : device_ids) {
            // Get list of all devices in the cluster connected to the passed in device_ids
            const auto& mmio_device_id = env_impl_.get_cluster().get_associated_mmio_device(device_id);
            for (const auto& mmio_controlled_device_id :
                 env_impl_.get_cluster().get_devices_controlled_by_mmio_device(mmio_device_id)) {
                devices_to_activate.insert(mmio_controlled_device_id);
            }
        }
    }

    // Only can launch Fabric if all devices in the local fabric meshes are active.
    // Checked before activating any device so that a rejected open leaves no devices open.
    tt_fabric::FabricConfig fabric_config = ctx_.get_fabric_config();
    if (tt_fabric::is_tt_fabric_config(fabric_config) and
        tt_fabric::has_flag(ctx_.get_fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC) and
        !env_impl_.get_cluster().is_mock_or_emulated()) {
        const auto& control_plane = env_impl_.get_control_plane();
        for (const auto& mesh_id : control_plane.get_local_mesh_id_bindings()) {
            for (const auto& mesh_coord : control_plane.get_coord_range(mesh_id, tt_fabric::MeshScope::LOCAL)) {
                const auto fabric_chip_id = control_plane.get_mesh_graph().coordinate_to_chip(mesh_id, mesh_coord);
                const ChipId device_id = control_plane.get_physical_chip_id_from_fabric_node_id(
                    tt_fabric::FabricNodeId(mesh_id, fabric_chip_id));
                // Fabric currently requires all devices to be active
                TT_FATAL(
                    devices_to_activate.contains(device_id) || this->is_device_active(device_id),
                    "Fabric is being used but Device {} is not active. "
                    "This may indicate that the fabric was launched on a subset of the devices available in the "
                    "system, which is currently not supported. "
                    "To launch on a subset of devices, first create a MeshDevice of the full system size, then create "
                    "submeshes accordingly.\n"
                    "For example, on a 6u system (8x4), if you wanted to run a 2x4 workload you could do:\n"
                    "ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)\n"
                    "mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(8, 4))\n"
                    "submesh = mesh_device.create_submesh(ttnn.MeshShape(2, 4))",
                    device_id);
            }
        }
    }

    std::vector<Device*> activated_devices;
    activated_devices.reserve(devices_to_activate.size());
    for (const auto& device_id : devices_to_activate) {
        if (not this->is_device_active(device_id)) {
            this->activate_device(device_id);
            activated_devices.push_back(this->get_device(device_id));
        }
    }

    // populate_fd_kernels_only needs to be done before Fabric initialization.
    // It allocates dispatch cores to dispatch_core_manager.
    auto dispatch_kernel_initializer = std::make_unique<DispatchKernelInitializer>(
        descriptor_,
        ctx_.get_dispatch_core_manager(),
        this,
        [this]() -> tt::tt_fabric::ControlPlane& { return env_impl_.get_control_plane(); },
        [this]() -> const tt::tt_metal::DispatchQueryManager& { return ctx_.get_dispatch_query_manager(); },
        [this](ChipId id) {
            auto& s = ctx_.dprint_server();
            return s && s.get() && s->reads_dispatch_cores(id);
        });
    if (!activated_devices.empty()) {
        dispatch_kernel_initializer->populate_fd_kernels_only(activated_devices);
    }
    initializers_[DispatchKernelInitializer::key] = std::move(dispatch_kernel_initializer);
}

void DeviceManager::initialize_profiler() {
    auto active_devices = this->get_all_active_devices();
    initializers_[ProfilerInitializer::key] =
        std::make_unique<ProfilerInitializer>(descriptor_, skip_remote_devices_, ctx_.profiler_state_manager().get());
    initializers_[ProfilerInitializer::key]->init(active_devices, init_done_);
    init_done_.insert(ProfilerInitializer::key);
    initializers_[ProfilerInitializer::key]->configure();
}

void DeviceManager::initialize_fabric_and_dispatch_fw() {
    if (using_fast_dispatch_ && env_impl_.get_cluster().is_galaxy_cluster()) {
        log_info(
            tt::LogMetal, "Initializing Fabric and Dispatch Firmware for Galaxy cluster (this may take a few minutes)");
    }

    auto active_devices = this->get_all_active_devices();

    // These run before the fabric and dispatch firmware start. Measuring the tile clock offsets needs the Tensix, eth
    // and DRAM cores to itself, and a fabric router that runs the device-to-device sync must not read what an earlier
    // process left in its L1.
    if (env_impl_.get_rtoptions().get_streaming_profiler_enabled()) {
        streaming_profiler::measure_tile_clock_offsets(active_devices, ctx_.get_context_id());
        streaming_profiler::link_sync::clear_port_state(active_devices, ctx_.get_context_id());
    }

    initializers_[FabricFirmwareInitializer::key] =
        std::make_unique<FabricFirmwareInitializer>(descriptor_, env_impl_.get_control_plane());
    initializers_[FabricFirmwareInitializer::key]->init(active_devices, init_done_);
    init_done_.insert(FabricFirmwareInitializer::key);

    initializers_[DispatchKernelInitializer::key]->init(active_devices, init_done_);
    init_done_.insert(DispatchKernelInitializer::key);

    initializers_[DispatchKernelInitializer::key]->configure();
    initializers_[FabricFirmwareInitializer::key]->configure();

    // The fabric routers change the ethernet keepalive traffic, so rates of the running system are measured now.
    for (auto* device : active_devices) {
        host_capture::after_firmware_start(ctx_, *device);
    }

    log_trace(tt::LogMetal, "Fabric and Dispatch Firmware initialized");
}

void DeviceManager::reset_dispatch_topology() {
    initializers_.erase(DispatchKernelInitializer::key);
    init_done_.insert(DispatchKernelInitializer::key);
}

void DeviceManager::initialize_dispatch_firmware(bool force_recreate_topology) {
    // This function is used by DispatchContext for manual FD setup.
    // It will re initialize the dispatch firmware on the active devices after it was manually disabled
    auto active_devices = this->get_all_active_devices();
    init_done_.erase(DispatchKernelInitializer::key);
    if (force_recreate_topology) {
        reset_dispatch_topology();
        // Create the initializer from scratch if this is the first time FD is being dynamically initialized.
        // Or recreate the initializer after reset (it was erased so that topology can be recreated for FD).
        auto dispatch_kernel_initializer = std::make_unique<DispatchKernelInitializer>(
            descriptor_,
            ctx_.get_dispatch_core_manager(),
            this,
            [this]() -> tt::tt_fabric::ControlPlane& { return env_impl_.get_control_plane(); },
            [this]() -> const tt::tt_metal::DispatchQueryManager& { return ctx_.get_dispatch_query_manager(); },
            [this](ChipId id) {
                auto& s = ctx_.dprint_server();
                return s && s.get() && s->reads_dispatch_cores(id);
            });
        if (!active_devices.empty()) {
            dispatch_kernel_initializer->populate_fd_kernels_only(active_devices);
        }
        initializers_[DispatchKernelInitializer::key] = std::move(dispatch_kernel_initializer);
    }
    initializers_[DispatchKernelInitializer::key]->init(active_devices, init_done_);
    initializers_[DispatchKernelInitializer::key]->configure();
    init_done_.insert(DispatchKernelInitializer::key);
}

const std::unordered_set<CoreCoord>& DeviceManager::get_virtual_dispatch_cores(ChipId dev_id) const {
    if (!initializers_.contains(DispatchKernelInitializer::key)) {
        // Dispatch firmware is not initialized in minimal mode
        return this->empty_container_;
    }
    auto* dispatch_kernel_initializer =
        dynamic_cast<DispatchKernelInitializer*>(initializers_.at(DispatchKernelInitializer::key).get());
    TT_ASSERT(
        dispatch_kernel_initializer != nullptr,
        "Expected DispatchKernelInitializer but got different FirmwareInitializer subclass");
    return dispatch_kernel_initializer->get_virtual_dispatch_cores(dev_id);
}

const std::unordered_set<CoreCoord>& DeviceManager::get_virtual_dispatch_routing_cores(ChipId dev_id) const {
    if (!initializers_.contains(DispatchKernelInitializer::key)) {
        // Dispatch firmware is not initialized in minimal mode
        return this->empty_container_;
    }
    auto* dispatch_kernel_initializer =
        dynamic_cast<DispatchKernelInitializer*>(initializers_.at(DispatchKernelInitializer::key).get());
    TT_ASSERT(
        dispatch_kernel_initializer != nullptr,
        "Expected DispatchKernelInitializer but got different FirmwareInitializer subclass");
    return dispatch_kernel_initializer->get_virtual_dispatch_routing_cores(dev_id);
}

void DeviceManager::init_firmware_on_active_devices() {
    auto active_devices = this->get_all_active_devices();

    initializers_[CommandQueueInitializer::key] =
        std::make_unique<CommandQueueInitializer>(descriptor_, skip_remote_devices_);
    initializers_[CommandQueueInitializer::key]->init(active_devices, init_done_);
    init_done_.insert(CommandQueueInitializer::key);

    if (init_profiler_) {
        this->initialize_profiler();
    }
    if (initialize_fabric_and_dispatch_fw_) {
        this->initialize_fabric_and_dispatch_fw();
    }
}

DeviceManager::DeviceManager(MetalEnv& env, MetalContext& ctx) :
    env_(env), env_impl_(MetalEnvAccessor(env).impl()), ctx_(ctx) {
    ZoneScoped;
    log_debug(tt::LogMetal, "DeviceManager constructor");
}

Device* DeviceManager::get_active_device(ChipId device_id) const {
    auto* device = get_device(device_id);
    TT_ASSERT(device != nullptr, "DeviceManager does not contain device {}", device_id);
    TT_ASSERT(device->is_initialized(), "Device {} is not initialized", device_id);
    return device;
}

std::vector<Device*> DeviceManager::get_all_active_devices() const {
    std::vector<Device*> user_devices;
    user_devices.reserve(this->devices_.size());
    for (const auto& device : this->devices_) {
        if (device && device->is_initialized()) {
            user_devices.push_back(device.get());
        }
    }
    return user_devices;
}

// Get all active device ids
// This function needs to be thread-safe as its called in inspector::data on a different thread
std::vector<ChipId> DeviceManager::get_all_active_device_ids() const {
    std::vector<ChipId> device_ids;
    std::lock_guard<std::mutex> lock(this->lock_);
    device_ids.reserve(this->devices_.size());
    for (const auto& device : devices_) {
        if (device && device->is_initialized()) {
            device_ids.emplace_back(device->id());
        }
    }
    return device_ids;
}

// Get all command queue event infos for all active devices
// The key is the device id and the value is a vector of event ids for each command queue
// This function needs to be thread-safe as its called in inspector::data on a different thread
std::unordered_map<ChipId, std::vector<uint32_t>> DeviceManager::get_all_command_queue_event_infos() const {
    std::unordered_map<ChipId, std::vector<uint32_t>> cq_to_event_by_device;
    std::lock_guard<std::mutex> lock(lock_);
    cq_to_event_by_device.reserve(devices_.size());
    for (const auto& device : devices_) {
        if (device && device->is_initialized()) {
            auto& vec = cq_to_event_by_device[device->id()];
            const auto num_hw_cqs = device->num_hw_cqs();
            vec.resize(num_hw_cqs);
            for (size_t cq_id = 0; cq_id < num_hw_cqs; cq_id++) {
                const auto event_id = device->sysmem_manager().get_last_issued_event(static_cast<uint8_t>(cq_id));
                vec[cq_id] = event_id;
            }
        }
    }
    return cq_to_event_by_device;
}

bool DeviceManager::is_dispatch_firmware_active() const {
    auto it = initializers_.find(DispatchKernelInitializer::key);
    return it != initializers_.end() && it->second->is_initialized();
}

bool DeviceManager::quiesce_fabric(std::optional<std::chrono::steady_clock::time_point> deadline) {
    auto it = initializers_.find(FabricFirmwareInitializer::key);
    if (it == initializers_.end() || !init_done_.contains(FabricFirmwareInitializer::key)) {
        return true;
    }
    auto* fabric_init = dynamic_cast<FabricFirmwareInitializer*>(it->second.get());
    TT_ASSERT(fabric_init != nullptr, "Expected FabricFirmwareInitializer");
    return fabric_init->quiesce_fabric(deadline);
}

bool DeviceManager::is_rt_profiler_device_init_complete(ChipId chip_id) const {
    std::lock_guard<std::mutex> lock(lock_);
    return rt_profiler_device_init_complete_.contains(chip_id);
}

void DeviceManager::mark_rt_profiler_device_init_complete(ChipId chip_id) {
    std::lock_guard<std::mutex> lock(lock_);
    rt_profiler_device_init_complete_.insert(chip_id);
}

void DeviceManager::clear_rt_profiler_device_init_complete(ChipId chip_id) {
    std::lock_guard<std::mutex> lock(lock_);
    rt_profiler_device_init_complete_.erase(chip_id);
}

bool DeviceManager::close_device(ChipId device_id) {
    // Sync and close one device
    // Currently can only call this on mmio chips, once we split dispatch kernel shutdown
    // from device close, we can call this on remote devices too
    ZoneScoped;
    const auto& mmio_device_id = env_impl_.get_cluster().get_associated_mmio_device(device_id);
    std::vector<Device*> devices_to_close;
    for (const auto& mmio_controlled_device_id :
         env_impl_.get_cluster().get_devices_controlled_by_mmio_device(mmio_device_id)) {
        auto* device = this->get_device(mmio_controlled_device_id);
        if (device && device->is_initialized()) {
            devices_to_close.push_back(device);
        }
    }
    return this->close_devices(devices_to_close);
}

bool DeviceManager::close_devices(const std::vector<Device*>& devices, bool /*skip_synchronize*/) {
    ZoneScoped;

    // Ordered, because we need to shutdown tunnels from the farthest to the closest.
    std::vector<ChipId> devices_to_close;

    // Loop over all devices and add remote devices to devices_to_close
    // For Galaxy if an mmio device's tunnels are being closed, close the mmio device as well
    std::unordered_set<ChipId> mmio_devices_to_close;
    for (const auto& dev : devices) {
        const auto& mmio_device_id = env_impl_.get_cluster().get_associated_mmio_device(dev->id());
        if (mmio_devices_to_close.contains(mmio_device_id)) {
            continue;
        }
        auto tunnels_from_mmio = env_impl_.get_cluster().get_tunnels_from_mmio_device(mmio_device_id);
        // iterate over all tunnels origination from this mmio device
        for (auto t : tunnels_from_mmio) {
            // iterate over all tunneled devices (tunnel stops) in this tunnel
            for (uint32_t ts = t.size() - 1; ts > 0; ts--) {
                if (this->is_device_active(t[ts])) {
                    devices_to_close.push_back(t[ts]);
                }
            }
        }
        devices_to_close.push_back(mmio_device_id);
        mmio_devices_to_close.insert(mmio_device_id);
    }

    // The command queues are drained by now, and the fabric still runs, so the last snapshot of a run sees neither
    // undelivered traffic nor the teardown of the routers.
    if (!ctx_.skip_hw_teardown_after_quiesce()) {
        for (const auto& dev_id : devices_to_close) {
            host_capture::end_run(ctx_, *this->get_active_device(dev_id));
        }
    }

    // Teardown in reverse initialization order.  Dispatch/Fabric/Profiler are
    // conditional because ScopedDevices is created with
    // initialize_fabric_and_dispatch_fw=false and the actual init happens later
    // in create_unit_meshes.  If an exception interrupts that second phase,
    // cleanup must still succeed for the components that *were* initialized.
    if (init_done_.contains(DispatchKernelInitializer::key)) {
        initializers_[DispatchKernelInitializer::key]->teardown(init_done_);
    }

    if (init_done_.contains(FabricFirmwareInitializer::key)) {
        initializers_[FabricFirmwareInitializer::key]->teardown(init_done_);
    }

    if (init_done_.contains(ProfilerInitializer::key)) {
        initializers_[ProfilerInitializer::key]->teardown(init_done_);
    }

    if (init_done_.contains(CommandQueueInitializer::key)) {
        initializers_[CommandQueueInitializer::key]->teardown(init_done_);
    }

    TT_FATAL(init_done_.empty(), "All firmware initializers must remove themselves from init_done_ during teardown");

    if (initializers_.contains(DispatchKernelInitializer::key)) {
        initializers_[DispatchKernelInitializer::key]->post_teardown();
    }
    if (initializers_.contains(FabricFirmwareInitializer::key)) {
        initializers_[FabricFirmwareInitializer::key]->post_teardown();
    }
    if (initializers_.contains(ProfilerInitializer::key)) {
        initializers_[ProfilerInitializer::key]->post_teardown();
    }
    if (initializers_.contains(CommandQueueInitializer::key)) {
        initializers_[CommandQueueInitializer::key]->post_teardown();
    }

    bool pass = true;
    for (const auto& dev_id : devices_to_close) {
        clear_rt_profiler_device_init_complete(dev_id);
        auto* dev = this->get_active_device(dev_id);
        pass &= dev->close();
    }

    return pass;
}

DeviceManager::~DeviceManager() {
    for (const auto& dev : this->devices_) {
        if (dev != nullptr and dev->is_initialized()) {
            clear_rt_profiler_device_init_complete(dev->id());
            // TODO: #13876, Was encountering issues with the DispatchMemMap being destroyed before the DeviceManager
            // destructor, which leads to device->close() hitting asserts. We need to move the ownership of
            // DispatchMemMap to the device, so it doesn't go out of scope before the device is closed.
            dev->close();
        }
    }
    this->devices_.clear();
    init_done_.clear();
    TT_FATAL(init_done_.empty(), "All firmware initializers must remove themselves from init_done_ during teardown");
    initializers_.clear();
    descriptor_.reset();
}
}  // namespace tt_metal
}  // namespace tt
