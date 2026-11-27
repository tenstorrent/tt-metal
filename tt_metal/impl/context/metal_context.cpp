// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/cleanup.hpp>
#include <tt_stl/fmt.hpp>
#include <cstdint>
#include <algorithm>
#include <memory>
#include <mutex>
#include <set>
#include <vector>

#include <tracy/Tracy.hpp>

#include "metal_context.hpp"
#include "simulator_termination.hpp"
#include "context_types.hpp"
#include <internal/service/service_core_manager.hpp>
#include "context/metal_env_accessor.hpp"
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include "impl/dispatch/dispatch_engine_cores.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "metal_env_impl.hpp"
#include "context_descriptor.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "device/firmware/risc_firmware_initializer.hpp"
#include "dispatch/dispatch_settings.hpp"
#include "jit_build/build_env_manager.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "fabric/fabric_host_utils.hpp"
#include "fabric/fabric_tensix_builder.hpp"
#include "llrt/core_descriptor.hpp"
#include "debug/dprint_server.hpp"
#include "debug/inspector/inspector.hpp"

#include "debug/inspector/data.hpp"
#include "debug/watcher_server.hpp"
#include "debug/noc_debugging.hpp"
#include "dispatch/topology.hpp"
#include "dispatch/dispatch_core_common.hpp"
#include "profiler/profiler_state_manager.hpp"
#include <experimental/fabric/control_plane.hpp>
#include <experimental/mock_device/mock_device.hpp>
#include "device/device_manager.hpp"
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <experimental/fabric/fabric.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>

#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include "dispatch/data_collector.hpp"
#include "dispatch/host_transfer_stats.hpp"
#include <tt-metalium/utils/math.hpp>

#include <dispatch/dispatch_query_manager.hpp>
#include <dispatch/dispatch_core_manager.hpp>
#include <llrt/tt_cluster.hpp>
#include <dispatch/dispatch_mem_map.hpp>

namespace tt::tt_metal {

// MetalContext destructor is private, so we can't use a unique_ptr to manage the instance.
std::array<std::atomic<MetalContext*>, MAX_CONTEXT_COUNT> g_instances{};
std::atomic<MetalEnv*> g_default_env =
    nullptr;  // used for implicit creation of the default context -- legacy behaviour
std::mutex g_instance_mutex;
// request_default_chip_access(), kept for the default context: taken when it is created, implicitly or from a MetalEnv
std::atomic<ChipAccess> g_default_chip_access_request = ChipAccess::Live;
bool registered_handlers = false;

namespace {

void check_context_id(ContextId context_id) {
    TT_FATAL(context_id.get() >= 0, "context_id {} is invalid.", context_id);
    TT_FATAL(
        context_id.get() < MAX_CONTEXT_COUNT,
        "context_id {} is out of range (max {}).",
        context_id.get(),
        MAX_CONTEXT_COUNT);
}

ContextId find_free_context_id_locked() {
    // Slot 0 is reserved for the silicon context.
    for (int index = DEFAULT_CONTEXT_ID.get() + 1; index < MAX_CONTEXT_COUNT; ++index) {
        if (g_instances[index] == nullptr) {
            return ContextId{index};
        }
    }
    TT_THROW("Maximum MetalContext count ({}) reached.", MAX_CONTEXT_COUNT);
}

// Helper function to validate worker_l1_size, also updates it if it's 0.
void validate_worker_l1_size(size_t& worker_l1_size, const Hal& hal) {
    if (worker_l1_size == 0) {
        worker_l1_size = hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    }
    size_t max_worker_l1_size = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) +
                                hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) -
                                hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::KERNEL_CONFIG);
    TT_FATAL(
        worker_l1_size <= max_worker_l1_size,
        "Worker L1 size {} is larger than max size {}",
        worker_l1_size,
        max_worker_l1_size);
}
}  // namespace

ContextId extract_context_id(const IDevice* device) {
    if (const auto* device_concrete = dynamic_cast<const Device*>(device)) {
        return device_concrete->get_context_id();  // Its mesh's, without locking the mesh.
    }
    const auto mesh_device = const_cast<IDevice*>(device)->get_mesh_device();  // get_mesh_device is not const
    TT_ASSERT(mesh_device != nullptr, "Device is neither a Device nor part of a MeshDevice");
    return mesh_device->impl().get_context_id();
}

void MetalContext::initialize_device_manager(
    const std::vector<ChipId>& device_ids,
    uint8_t num_hw_cqs,
    size_t l1_small_size,
    size_t trace_region_size,
    const tt_metal::DispatchCoreConfig& dispatch_core_config,
    ttsl::Span<const std::uint32_t> l1_bank_remap,
    size_t worker_l1_size,
    bool init_profiler,
    bool initialize_fabric_and_dispatch_fw) {
    initialize(dispatch_core_config, num_hw_cqs, {l1_bank_remap.begin(), l1_bank_remap.end()}, worker_l1_size);
    init_context_descriptor(num_hw_cqs, l1_small_size, trace_region_size, worker_l1_size);
    // A context without chip access that fails to open its first devices is not left half-open and marked
    // initialized, for the next open with the same parameters to build on: it was never on a chip, so it is closed and
    // torn down here, and the next open starts from nothing. Not when devices of this context were already open:
    // they are another mesh's, and the failed open leaves them and the context as a context with chip access is left,
    // which is as main leaves it. The guard runs in a destructor, so nothing in it may throw.
    const bool no_device_was_open = device_manager_->get_all_active_devices().empty();
    auto undo_open_without_chip_access = ttsl::make_cleanup([this, no_device_was_open]() noexcept {
        if (chip_access() != ChipAccess::None || !no_device_was_open) {
            return;
        }
        try {
            device_manager_->close_devices(device_manager_->get_all_active_devices(), /*skip_synchronize=*/true);
        } catch (const std::exception& e) {
            log_warning(tt::LogMetal, "Closing the devices of a failed open without chip access: {}", e.what());
        } catch (...) {
            log_warning(tt::LogMetal, "Closing the devices of a failed open without chip access failed");
        }
        teardown_failed_open();
    });
    device_manager_->initialize(device_ids, init_profiler, initialize_fabric_and_dispatch_fw, context_descriptor_);
    std::move(undo_open_without_chip_access).cancel();
}

void MetalContext::initialize(
    const DispatchCoreConfig& dispatch_core_config,
    uint8_t num_hw_cqs,
    const BankMapping& l1_bank_remap,
    size_t worker_l1_size,
    bool minimal) {
    ZoneScoped;

    // Workaround for galaxy, need to always re-init
    if (rtoptions().get_force_context_reinit() or get_cluster().is_galaxy_cluster()) {
        force_reinit_ = true;
    }
    // Fabric config changes (e.g. legacy DeviceManager enabling dispatch fabric) also force a re-init.
    if (MetalEnvAccessor(*env_).impl().consume_force_reinit()) {
        force_reinit_ = true;
    }
    // After an L1 ECC halt, tear down so the dispatch cores stuck on the halted worker are reset.
    if (l1_ecc_halt_detected()) {
        force_reinit_ = true;
    }

    const size_t fw_compile_hash = std::hash<std::string>{}(rtoptions().get_compile_hash_string());
    validate_worker_l1_size(worker_l1_size, hal());

    // Fill an unset axis before the re-init comparison below. A caller with no axis preference passes
    // DispatchCoreConfig{}, and comparing that against the already-resolved stored config would read as a
    // parameter change and tear down a context that in fact matches. Resolving first also leaves the stored
    // snapshot complete, which get_dispatch_core_axis() now requires.
    DispatchCoreConfig resolved_config(
        dispatch_core_config.get_dispatch_core_type(),
        resolve_dispatch_core_axis(dispatch_core_config, get_cluster().arch(), get_fabric_tensix_config()));

    const ChipAccess access = decide_chip_access();
    if (initialized_ && access != chip_access()) {
        // A context that launched nothing cannot serve an open with chip access, and the other way round.
        TT_FATAL(
            !devices_open(),
            "Cannot change the chip access of a MetalContext (to {}) while MeshDevices created from it are open. "
            "Close them first.",
            access == ChipAccess::Live ? "Live" : "None");
        log_debug(tt::LogAlways, "Closing and re-initializing MetalContext with another chip access.");
        teardown();
        force_reinit_ = false;
    }

    if (initialized_) {
        if (dispatch_core_config_ != resolved_config or num_hw_cqs != num_hw_cqs_ or
            worker_l1_size_ != worker_l1_size or l1_bank_remap != l1_bank_remap_ or
            fw_compile_hash != fw_compile_hash_) {
            // The legacy implicit context keeps tearing down underneath open devices; an explicit MetalEnv refuses.
            const bool devices_open = device_manager_ && device_manager_->is_initialized() &&
                                      !device_manager_->get_all_active_devices().empty();
            TT_FATAL(
                env_owned_ || !devices_open,
                "Cannot change num_command_queues ({} -> {}), dispatch_core_config or worker_l1_size ({} -> {}) of a "
                "MetalEnv while MeshDevices created from it are open. Close them first.",
                num_hw_cqs_,
                num_hw_cqs,
                worker_l1_size_,
                worker_l1_size);
            log_warning(tt::LogAlways, "Closing and re-initializing MetalContext with new parameters.");
            teardown();
        } else {
            // Re-init request with the same parameters, do nothing unless force re-init requested.
            if (force_reinit_) {
                force_reinit_ = false;
                log_debug(
                    tt::LogAlways,
                    "Closing and re-initializing MetalContext with same parameters due to force_reinit flag.");
                teardown();
            } else {
                return;
            }
        }
    }
    // This initialize is the re-init a pending request asked for (e.g. fabric was set or disabled while no context was
    // initialized, as at the end of a dry pass): the next open with the same parameters must not do it again.
    force_reinit_ = false;
    // The one store of the context's chip access, and the cluster's I/O switch that follows it.
    chip_access_.store(access, std::memory_order_release);
    get_cluster().set_chip_io_enabled(access == ChipAccess::Live);
    // run_launch_phase below releases any BRISC still halted and zeroes every halt record.
    set_l1_ecc_halt_detected(false);

    initialized_ = true;
    // As in initialize_device_manager(): a context without chip access that fails part-way is torn down again.
    auto undo_init_without_chip_access = ttsl::make_cleanup([this, access]() noexcept {
        if (access == ChipAccess::None) {
            teardown_failed_open();
        }
    });

    // Store the resolved config
    dispatch_core_config_ = resolved_config;
    num_hw_cqs_ = num_hw_cqs;
    worker_l1_size_ = worker_l1_size;
    l1_bank_remap_ = l1_bank_remap;
    fw_compile_hash_ = fw_compile_hash;
    std::uint32_t max_alignment = std::max(hal().get_alignment(HalMemType::DRAM), hal().get_alignment(HalMemType::L1));
    worker_l1_unreserved_start_ = tt::align(
        hal().get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) +
            hal().get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) - worker_l1_size_,
        max_alignment);

    // Initialize inspector
    if (this->get_cluster().get_target_device_type() != tt::TargetDevice::Mock) {
        std::optional<int> rank;
        if (distributed::multihost::DistributedContext::is_initialized()) {
            auto world_context = distributed::multihost::DistributedContext::get_world_context();
            if (*(world_context->size()) > 1) {
                rank = *world_context->rank();
            }
        }
        inspector_data_ = Inspector::initialize(rank, get_context_id());
        // Set fw_compile_hash for Inspector RPC build environment info
        Inspector::set_build_env_fw_compile_hash(fw_compile_hash);
    }
    // Reset timeout detection state
    dispatch_timeout_detection_processed_ = false;

    // Initialize dispatch state
    dispatch_core_manager_ = std::make_unique<dispatch_core_manager>(
        dispatch_core_config_, num_hw_cqs, MetalEnvAccessor(*this->env_).impl(), *this);
    dispatch_query_manager_ =
        std::make_unique<DispatchQueryManager>(*this->env_, *dispatch_core_manager_, dispatch_core_config_, num_hw_cqs);
    const bool is_galaxy_cluster = get_cluster().is_galaxy_cluster();
    // Build the single canonical DispatchMemMap for the core type we actually dispatch on. On Quasar the dispatch
    // engine runs on DISPATCH cores (resolved per-device from the soc descriptor), which differs from the WORKER/ETH
    // config core type; elsewhere the resolved type matches the config core type.
    CoreType dispatch_core_type = get_core_type_from_config(dispatch_core_config_);
    const auto& cluster = get_cluster();
    if (env_ != nullptr && cluster.arch() == tt::ARCH::QUASAR && !cluster.all_chip_ids().empty()) {
        const ChipId device_id = *cluster.all_chip_ids().begin();
        dispatch_core_type =
            resolve_dispatch_core_type(MetalEnvAccessor(*env_).impl(), device_id, dispatch_core_config_);
    }
    const CommandQueueDispatchLayout& cq_dispatch_layout = dispatch_query_manager_->cq_dispatch_layout();
    dispatch_mem_map_ = std::make_unique<DispatchMemMap>(
        dispatch_core_type, num_hw_cqs, hal(), is_galaxy_cluster, cq_dispatch_layout, rtoptions());
    // Initialize debug servers. Attaching individual devices done below
    rtoptions().resolve_fabric_node_ids_to_chip_ids(this->get_control_plane());
    rtoptions().resolve_mesh_coords_to_chip_ids(this->get_system_mesh());
    if (rtoptions().get_feature_enabled(tt::llrt::RunTimeDebugFeatureDprint)) {
        TT_FATAL(!rtoptions().get_profiler_enabled(), "Both DPRINT and Profiler cannot be enabled at the same time.");
        dprint_server_ = std::make_unique<DPrintServer>(this, *this->env_, num_hw_cqs, dispatch_core_config_);
    }
    // Emulated devices have no firmware for the watcher to poll; skip it. A null
    // watcher is handled downstream (kernel registration, teardown).
    if (get_cluster().get_target_device_type() != tt::TargetDevice::Emule) {
        watcher_server_ = std::make_unique<WatcherServer>(*this->env_);
    }
    noc_debug_state_ = std::make_unique<NOCDebugState>();

    if (rtoptions().get_experimental_noc_debug_dump_enabled()) {
        TT_FATAL(
            !rtoptions().get_feature_enabled(tt::llrt::RunTimeDebugFeatureDprint),
            "Both DPRINT and NOC debug dump cannot be enabled at the same time.");
        TT_FATAL(
            !rtoptions().get_watcher_enabled(), "Both Watcher and NOC debug dump cannot be enabled at the same time.");
    }

    if (rtoptions().get_profiler_enabled()) {
        profiler_state_manager_ = std::make_unique<ProfilerStateManager>(*this);
    }

    data_collector_ = std::make_unique<DataCollector>(MetalEnvAccessor(*this->env_).impl());

    // Minimal setup, don't initialize FW/Dispatch/etc.
    if (minimal) {
        std::move(undo_init_without_chip_access).cancel();
        return;
    }

    // Clear state, build FW
    auto all_devices = get_cluster().all_chip_ids();
    std::set<ChipId> device_ids(all_devices.begin(), all_devices.end());

    init_risc_fw_context_descriptor(num_hw_cqs_, worker_l1_size_);
    risc_firmware_initializer_ = std::make_unique<RiscFirmwareInitializer>(
        risc_fw_context_descriptor_, std::bind(&MetalContext::get_control_plane, this), *dispatch_core_manager_);

    risc_firmware_initializer_->run_async_build_phase(device_ids);

    // Set internal routing for active ethernet cores, this is required for our FW to run
    if (has_flag(get_fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC) &&
        get_cluster().launches_firmware()) {
        // Only Wormhole non-Galaxy clusters reach remote chips through UMD ethernet gateways.
        if (tt_fabric::is_tt_fabric_config(get_fabric_config()) && get_cluster().arch() == tt::ARCH::WORMHOLE_B0 &&
            !get_cluster().is_galaxy_cluster()) {
            // The channel lookup reads the fabric routing tables. A control plane rebuilt after SetFabricConfig (e.g.
            // by initialize_control_plane()) has none until DeviceManager configures fabric, so configure it here.
            this->initialize_fabric_config();
            // Pin UMD's remote-transfer cores here, before the watcher attaches and firmware launches: UMD does not
            // lock its core list against concurrent remote transfers.
            for (const auto& [mmio_chip, eth_chans] :
                 tt_fabric::get_remote_transfer_dispatch_channels(this->get_control_plane(), get_cluster())) {
                get_cluster().configure_ethernet_cores_for_remote_transfers(mmio_chip, eth_chans);
            }
        }
        get_cluster().set_internal_routing_info_for_ethernet_cores(this->get_control_plane(), true);
    }

    // Initialize debug tools, reset cores, init FW
    if (dprint_server_) {
        dprint_server_->attach_devices();
    }
    if (watcher_server_ && access == ChipAccess::Live) {
        watcher_server_->init_devices();
    }

    risc_firmware_initializer_->run_launch_phase(device_ids);

    // Watcher needs to init before FW since FW needs watcher mailboxes to be set up, and needs to attach after FW
    // starts since it also writes to watcher mailboxes.
    if (watcher_server_ && access == ChipAccess::Live) {
        watcher_server_->attach_devices();
    }
    std::move(undo_init_without_chip_access).cancel();
}

// IMPORTANT: This function is registered as an atexit handler. Creating threads during program termination may cause
// undefined behavior. Do not create threads in this function or any functions it calls.
void MetalContext::reinitialize_dispatch_managers() {
    // Reinitialize dispatch core manager and query manager to pick up current dispatch mode
    // This refreshes cached dispatch/compute core allocations when transitioning SD<->FD
    dispatch_core_manager_ = std::make_unique<dispatch_core_manager>(
        dispatch_core_config_, num_hw_cqs_, MetalEnvAccessor(*this->env_).impl(), *this);
    dispatch_query_manager_ = std::make_unique<DispatchQueryManager>(
        *this->env_, *dispatch_core_manager_, dispatch_core_config_, num_hw_cqs_);
}

void MetalContext::set_fast_dispatch_mode(bool enable) {
    rtoptions().set_fast_dispatch(enable);
    reinitialize_dispatch_managers();
}

void MetalContext::teardown() {
    ZoneScoped;

    if (!initialized_) {
        return;
    }
    initialized_ = false;

    if (data_collector_) {
        data_collector_->DumpData();
        data_collector_.reset();
    }
    if (host_transfer_stats_->enabled()) {
        host_transfer_stats_->log_summary();
        host_transfer_stats_->reset();
    }

    if (dprint_server_) {
        if (!get_cluster().is_mock_or_emulated()) {
            dprint_server_->detach_devices();
        }
        dprint_server_.reset();
    }

    // Also on a context without chip access: with no server thread running, detach only closes the kernel-name files
    // that kernel registration opened. Skipping it leaks two file descriptors per open. There is no server yet when
    // an initialize() that failed before creating it is torn down.
    if (watcher_server_ && !get_cluster().is_mock_or_emulated()) {
        watcher_server_->detach_devices();
    }
    watcher_server_.reset();

    if (risc_firmware_initializer_) {
        risc_firmware_initializer_->teardown(risc_fw_init_done_);
        risc_firmware_initializer_.reset();
    }
    risc_fw_context_descriptor_.reset();

    if (profiler_state_manager_) {
        profiler_state_manager_.reset();
    }

    teardown_dispatch_state();

    // Clear dispatch, dispatch_s and prefetcher core info in inspector data
    Inspector::clear_all_core_info();
    // Destroy inspector before cluster to prevent RPC handlers from accessing destroyed cluster
    inspector_data_.reset();

    noc_debug_state_.reset();

    // Last: the steps above skip the chip on a context without chip access. A context that is not initialized has
    // none to speak of, and the cluster is as it was created.
    chip_access_.store(ChipAccess::Live, std::memory_order_release);
    get_cluster().set_chip_io_enabled(true);
}

void MetalContext::teardown_failed_open() noexcept {
    try {
        teardown();
        return;
    } catch (const std::exception& e) {
        log_warning(tt::LogMetal, "Tearing down a Metal context whose open without chip access failed: {}", e.what());
    } catch (...) {
        log_warning(tt::LogMetal, "Tearing down a Metal context whose open without chip access failed");
    }
    // What teardown() does first and last, so that the next open finds a context that is not initialized.
    initialized_ = false;
    chip_access_.store(ChipAccess::Live, std::memory_order_release);
    get_cluster().set_chip_io_enabled(true);
}

bool MetalContext::devices_open() const {
    return device_manager_ && device_manager_->is_initialized() && !device_manager_->get_all_active_devices().empty();
}

const char* MetalContext::reason_to_keep_chip_access(
    bool mock_or_emulated, bool more_than_one_rank, const llrt::RunTimeOptions& rtoptions) {
    if (mock_or_emulated) {
        return "mock or emulated cluster";
    }
    // Opening a mesh and building a control plane are collective steps of all ranks. A caller that opens without chip
    // access on one rank and not on another (a dry body that ended early on one of them) would leave the others
    // waiting, so a multi-host job is not offered it.
    if (more_than_one_rank) {
        return "multi-host";
    }
    if (rtoptions.get_watcher_enabled()) {
        return "watcher";
    }
    if (rtoptions.get_profiler_enabled()) {
        return "profiler";
    }
    if (rtoptions.get_streaming_profiler_enabled()) {
        return "streaming profiler";
    }
    if (rtoptions.get_feature_enabled(tt::llrt::RunTimeDebugFeatureDprint)) {
        return "dprint";
    }
    return nullptr;
}

ChipAccess MetalContext::decide_chip_access() {
    if (chip_access_request_.load(std::memory_order_acquire) == ChipAccess::Live) {
        return ChipAccess::Live;
    }
    // The whole job's ranks, not this context's after a split (get_current_world()).
    const bool more_than_one_rank = distributed::multihost::DistributedContext::is_initialized() &&
                                    *distributed::multihost::DistributedContext::get_world_context()->size() > 1;
    const char* needs_chip =
        reason_to_keep_chip_access(get_cluster().is_mock_or_emulated(), more_than_one_rank, rtoptions());
    if (needs_chip == nullptr) {
        return ChipAccess::None;
    }
    // Never quietly: counted for whoever asked, and each reason is a warning the first time.
    if (chip_access_fallbacks_[needs_chip]++ == 0) {
        log_warning(
            tt::LogMetal,
            "No chip access was requested for this Metal context, but it is opened with chip access (reset, firmware, "
            "launch), and so is every later open for the same reason: {}",
            needs_chip);
    }
    return ChipAccess::Live;
}

void MetalContext::request_chip_access(ChipAccess access) {
    const bool leaves_none = initialized_ && chip_access() == ChipAccess::None && access == ChipAccess::Live;
    TT_FATAL(
        !(leaves_none && devices_open()),
        "Chip access Live was requested while devices opened without chip access are still open. Close them first: "
        "they hold no firmware to talk to, and the next open initializes the chips from scratch.");
    chip_access_request_.store(access, std::memory_order_release);
    if (leaves_none) {
        // Nothing of it is on a chip and no device is open: torn down now, not at the next open, so that the cluster's
        // chip I/O is on again from here.
        teardown();
    }
}

void MetalContext::request_default_chip_access(ChipAccess access) {
    // Asking must not create the default context. The context is asked first: when it refuses, nothing is kept.
    if (instance_exists()) {
        instance().request_chip_access(access);
    }
    g_default_chip_access_request.store(access, std::memory_order_release);
}

bool MetalContext::instance_exists(ContextId context_id) {
    check_context_id(context_id);
    return g_instances[context_id.get()].load(std::memory_order_acquire) != nullptr;
}

bool MetalContext::devices_open_in(const MetalEnvImpl& env_impl) {
    for (const auto& slot : g_instances) {
        const MetalContext* context = slot.load(std::memory_order_acquire);
        if (context != nullptr && &MetalEnvAccessor(*context->env_).impl() == &env_impl && context->devices_open()) {
            return true;
        }
    }
    return false;
}

MetalContext& MetalContext::instance(ContextId context_id) {
    check_context_id(context_id);
    int index = context_id.get();
    MetalContext* instance = g_instances[index].load(std::memory_order_acquire);
    if (instance) {
        // There is a potential race condition here if the instance is being torn down while this call is running or
        // while the caller is using the instance. We assume that if teardown is in progress, this call must be coming
        // from the teardown process (maybe on one of several threads) and is synchronized with the teardown.
        return *instance;
    }
    std::lock_guard lock(g_instance_mutex);
    // Check again in case another thread created the instance while we were waiting for the lock.
    instance = g_instances[index].load(std::memory_order_acquire);
    if (!instance) {
        // SILICON_CONTEXT_ID is implicitly created to match legacy behaviour.
        TT_FATAL(
            context_id == DEFAULT_CONTEXT_ID,
            "No MetalContext instance for context_id {}. Create one via create_instance().",
            context_id);
        // Internal-only bridge for legacy bare MetalContext::instance() callers (~hundreds
        // across tt_metal/, kernel.cpp, program.cpp, dispatch.cpp, etc.) in mock-only or
        // coexistence flows: if no default context exists yet but a non-default does
        // (e.g. a mock cluster context owned by a MetalEnv), return that one instead of
        // implicitly opening the silicon default. The silicon default is only auto-created
        // when no other context exists at all, preserving legacy single-cluster behaviour.
        //
        // This fallback is intentionally not exposed as a public API (#38445 review):
        // every public-API caller that needs a specific cluster's context must request it
        // explicitly via MetalContext::instance(ContextId). The fallback exists only as a
        // bridge until those legacy bare callers migrate to the explicit form, tracked as
        // the per-context refactor of #38445.
        for (int i = DEFAULT_CONTEXT_ID.get() + 1; i < MAX_CONTEXT_COUNT; ++i) {
            if (auto* existing = g_instances[i].load(std::memory_order_acquire)) {
                return *existing;
            }
        }
        create_default_instance_implicit_locked();
        register_handlers_locked();
        instance = g_instances[DEFAULT_CONTEXT_ID.get()].load(std::memory_order_acquire);
    }
    return *instance;
}

ContextId MetalContext::create_default_instance_implicit_locked() {
    if (g_instances[DEFAULT_CONTEXT_ID.get()].load(std::memory_order_acquire) != nullptr) {
        TT_THROW("Only one silicon MetalContext instance may exist; context_id 0 is already in use.");
    }

    MetalEnvDescriptor desc{};
    if (auto mock_cluster_desc = experimental::get_mock_cluster_desc()) {
        log_info(tt::LogMetal, "Using programmatically configured mock mode: {}", *mock_cluster_desc);
        desc.mock_cluster_desc_path = std::move(*mock_cluster_desc);
    }
    g_default_env = new MetalEnv(std::move(desc));
    MetalContext* instance = new MetalContext(DEFAULT_CONTEXT_ID, *g_default_env);
    // Set the env_owned_ to true so the MetalContext destructor will delete the env_
    instance->env_owned_ = true;
    instance->chip_access_request_.store(
        g_default_chip_access_request.load(std::memory_order_acquire), std::memory_order_release);

    g_instances[DEFAULT_CONTEXT_ID.get()].store(instance, std::memory_order_release);
    return DEFAULT_CONTEXT_ID;
}

ContextId MetalContext::create_instance(MetalEnv& env_to_use) {
    std::lock_guard lock(g_instance_mutex);
    register_handlers_locked();

    // Allow only one instance connected to a silicon cluster
    if (!MetalEnvAccessor(env_to_use).impl().get_rtoptions().get_mock_enabled()) {
        if (g_instances[DEFAULT_CONTEXT_ID.get()].load(std::memory_order_acquire) != nullptr) {
            TT_THROW("Only one silicon MetalContext instance may exist; context_id 0 is already in use.");
        }
        MetalContext* instance = new MetalContext(DEFAULT_CONTEXT_ID, env_to_use);
        // The default context takes the kept request also when it is created from a MetalEnv.
        instance->chip_access_request_.store(
            g_default_chip_access_request.load(std::memory_order_acquire), std::memory_order_release);
        g_instances[DEFAULT_CONTEXT_ID.get()].store(instance, std::memory_order_release);
        return DEFAULT_CONTEXT_ID;
    }

    ContextId context_id = find_free_context_id_locked();
    MetalContext* instance = new MetalContext(context_id, env_to_use);
    g_instances[context_id.get()].store(instance, std::memory_order_release);
    return context_id;
}

void MetalContext::destroy_instance(bool check_device_count, ContextId context_id) {
    check_context_id(context_id);
    // Don't lock g_instance_mutex to avoid deadlocking with instance() calls. Teardown should only ever be called from
    // one thread while no work is being done on the MetalContext.
    int index = context_id.get();
    MetalContext* instance = g_instances[index].load(std::memory_order_acquire);
    if (!instance) {
        return;
    }
    if (check_device_count && instance->device_manager() && instance->device_manager()->is_initialized() &&
        !instance->device_manager()->get_all_active_devices().empty()) {
        TT_THROW("Cannot destroy MetalContext while devices are still open. Close all devices first.");
    }
    delete instance;
    // Only store to g_instance after the instance is deleted to allow MetalContext::instance() calls during teardown to
    // return the old instance.
    g_instances[index].store(nullptr, std::memory_order_release);
}

void MetalContext::destroy_all_instances(bool check_device_count) {
    for (int index = 0; index < MAX_CONTEXT_COUNT; ++index) {
        destroy_instance(check_device_count, ContextId{index});
    }
}

void MetalContext::register_handlers_locked() {
    if (!registered_handlers) {
        // Registered first so it runs after destroy_all_instances.
        install_simulator_termination_handler();
        std::atexit([]() {
            // Don't check device count because the destruction order is complicated and we can't guarantee that the
            // client isn't holding onto devices on process exit.
            MetalContext::destroy_all_instances(false);
        });
        // Registered last so it runs before destroy_all_instances, and a signal arriving during that
        // teardown bounds it instead of starting a second exit.
        install_simulator_exit_guard();
        registered_handlers = true;
    }
}

void MetalContext::teardown_dispatch_state() {
    dispatch_mem_map_.reset();
    device_manager_->reset_dispatch_topology();
    dispatch_query_manager_.reset();
    dispatch_core_manager_.reset();
}

MetalContext::MetalContext(ContextId context_id, tt::tt_metal::MetalEnv& metal_env) :
    env_(&metal_env), context_id_(context_id) {
    check_context_id(context_id);
    build_env_manager_ = std::make_unique<BuildEnvManager>(hal());
    // Construct before the dispatch managers: dispatch core (re)initialization queries it to exclude
    // claimed service cores from the FD pool.
    service_core_manager_ = std::make_unique<internal::ServiceCoreManager>(MetalEnvAccessor(*this->env_).impl(), *this);
    host_transfer_stats_ = std::make_unique<HostTransferStats>(rtoptions().get_host_transfer_stats_enabled());
    device_manager_ = std::make_unique<DeviceManager>(metal_env, *this);
}

MetalContext::~MetalContext() {
    teardown();
    device_manager_.reset();
    if (env_owned_) {
        delete env_;
    }
    env_ = nullptr;
}

tt::tt_metal::MetalEnv& MetalContext::get_env() {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return *env_;
}

// ─── Delegated accessors (Cluster / HAL / rtoptions) ─────────────────────────

llrt::RunTimeOptions& MetalContext::rtoptions() {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_rtoptions();
}

Cluster& MetalContext::get_cluster() {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_cluster();
}

const llrt::RunTimeOptions& MetalContext::rtoptions() const {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_rtoptions();
}

const Cluster& MetalContext::get_cluster() const {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_cluster();
}

const Hal& MetalContext::hal() const {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_hal();
}

// ─── Dispatch managers ────────────────────────────────────────────────────────

DispatchCoreConfig MetalContext::resolve_dispatch_core_config(
    std::optional<DispatchCoreType> type, std::optional<DispatchCoreAxis> axis) const {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    auto& env = MetalEnvAccessor(*env_).impl();
    if (!type.has_value()) {
        type = env.get_rtoptions().get_dispatch_core_type_override();
    }
    return tt::tt_metal::resolve_dispatch_core_config(
        env.get_cluster().arch(), env.get_fabric_tensix_config(), type, axis);
}

dispatch_core_manager& MetalContext::get_dispatch_core_manager() {
    if (!dispatch_core_manager_) {
        constexpr const char* reason = "Trying to get dispatch_core_manager before initializing it.";
        // The context is already unusable. Throwing lets gtest continue and hold the Zebu job.
        (void)release_simulator_session(1 /*exit_code*/, reason);
        TT_FATAL(false, "{}", reason);
    }
    return *dispatch_core_manager_;
}

internal::ServiceCoreManager& MetalContext::get_service_core_manager() {
    TT_FATAL(service_core_manager_, "Trying to get service_core_manager before initializing it.");
    return *service_core_manager_;
}

DispatchQueryManager& MetalContext::get_dispatch_query_manager() {
    TT_FATAL(dispatch_query_manager_, "Trying to get dispatch_query_manager before initializing it.");
    return *dispatch_query_manager_;
}

const DispatchMemMap& MetalContext::dispatch_mem_map() const {
    TT_FATAL(dispatch_mem_map_, "Tried to get dispatch_mem_map before initializing it.");
    return *dispatch_mem_map_;
}

// ─── Fabric / control plane / system mesh — delegated to MetalEnv ─────────────

tt::tt_fabric::ControlPlane& MetalContext::get_control_plane() {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_control_plane();
}

void MetalContext::initialize_control_plane() {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    MetalEnvAccessor(*env_).impl().initialize_control_plane();
}

distributed::SystemMesh& MetalContext::get_system_mesh() {
    TT_ASSERT(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_system_mesh();
}

void MetalContext::set_custom_fabric_topology(
    const std::string& mesh_graph_desc_file,
    const std::map<tt_fabric::FabricNodeId, ChipId>& logical_mesh_chip_id_to_physical_chip_id_mapping) {
    TT_FATAL(
        !device_manager_->is_initialized() || device_manager_->get_all_active_devices().empty(),
        "Modifying control plane requires no devices to be active");
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    MetalEnvAccessor(*env_).impl().set_custom_fabric_topology(
        mesh_graph_desc_file, logical_mesh_chip_id_to_physical_chip_id_mapping);
}

void MetalContext::set_default_fabric_topology() {
    TT_FATAL(
        !device_manager_->is_initialized() || device_manager_->get_all_active_devices().empty(),
        "Modifying control plane requires no devices to be active");
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    MetalEnvAccessor(*env_).impl().set_default_fabric_topology();
}

void MetalContext::set_fabric_config(
    tt_fabric::FabricConfig fabric_config,
    tt_fabric::FabricReliabilityMode reliability_mode,
    std::optional<uint8_t> num_routing_planes,
    tt_fabric::FabricTensixConfig fabric_tensix_config,
    tt_fabric::FabricUDMMode fabric_udm_mode,
    tt_fabric::FabricManagerMode fabric_manager,
    tt_fabric::FabricRouterConfig router_config) {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    // This env pointer was provided to both descriptors so they
    // will see the updated config as well
    MetalEnvAccessor(*env_).impl().set_fabric_config(
        fabric_config,
        reliability_mode,
        num_routing_planes,
        fabric_tensix_config,
        fabric_udm_mode,
        fabric_manager,
        router_config);
}

void MetalContext::initialize_fabric_config() {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    MetalEnvAccessor(*env_).impl().initialize_fabric_config();
}

void MetalContext::initialize_fabric_tensix_datamover_config() {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    auto& env_impl = MetalEnvAccessor(*env_).impl();
    if (!tt_fabric::is_tt_fabric_config(env_impl.get_fabric_config()) ||
        env_impl.get_fabric_tensix_config() == tt_fabric::FabricTensixConfig::DISABLED) {
        return;
    }

    tt_fabric::FabricTensixSessionInputs inputs{.active_devices = device_manager_->get_all_active_devices()};
    if (!inputs.active_devices.empty()) {
        // Mux core placement is the same on every device, so take it from the first one.
        const auto device_id = inputs.active_devices.front()->id();
        auto& dispatch_core_manager = get_dispatch_core_manager();
        const auto num_hw_cqs = dispatch_core_manager.get_num_hw_cqs();
        const auto dispatch_core_config = dispatch_core_manager.get_dispatch_core_config();
        inputs.logical_fabric_mux_cores =
            tt::get_logical_fabric_mux_cores(env_impl, device_id, num_hw_cqs, dispatch_core_config);
        inputs.logical_dispatch_mux_cores =
            tt::get_logical_dispatch_cores(env_impl, device_id, num_hw_cqs, dispatch_core_config);
    }
    env_impl.initialize_fabric_tensix_datamover_config(inputs);
}

tt_fabric::FabricConfig MetalContext::get_fabric_config() const {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_fabric_config();
}

tt_fabric::FabricReliabilityMode MetalContext::get_fabric_reliability_mode() const {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_fabric_reliability_mode();
}

const tt_fabric::FabricRouterConfig& MetalContext::get_fabric_router_config() const {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_fabric_router_config();
}

tt_fabric::FabricTensixConfig MetalContext::get_fabric_tensix_config() const {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_fabric_tensix_config();
}

tt_fabric::FabricUDMMode MetalContext::get_fabric_udm_mode() const {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_fabric_udm_mode();
}

tt_fabric::FabricManagerMode MetalContext::get_fabric_manager() const {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_fabric_manager();
}

// ─── Distributed context — delegated to MetalEnv ─────────────────────────────

const distributed::multihost::DistributedContext& MetalContext::full_world_distributed_context() const {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().full_world_distributed_context();
}

const distributed::multihost::DistributedContext& MetalContext::global_distributed_context() {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().global_distributed_context();
}

std::shared_ptr<distributed::multihost::DistributedContext> MetalContext::get_distributed_context_ptr() {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    return MetalEnvAccessor(*env_).impl().get_distributed_context_ptr();
}

void MetalContext::init_context_descriptor(
    int num_hw_cqs, size_t l1_small_size, size_t trace_region_size, size_t worker_l1_size) {
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");
    // Source the mock flag from rtoptions (the centralized env-var/programmatic parsing)
    // rather than re-detecting env vars here. get_target_device() == Mock is true for both
    // env-var and programmatic mock, and -- crucially -- false for Emule (which sets the same
    // TT_METAL_MOCK_CLUSTER_DESC_PATH but functionally executes kernels and must not skip
    // firmware init) and for Simulator.
    std::string mock_cluster_desc_path =
        rtoptions().get_target_device() == tt::TargetDevice::Mock ? rtoptions().get_mock_cluster_desc_path() : "";
    context_descriptor_ = std::make_shared<ContextDescriptor>(
        env_,
        this,
        num_hw_cqs,
        l1_small_size,
        trace_region_size,
        worker_l1_size,
        dispatch_core_config_,
        l1_bank_remap_,
        mock_cluster_desc_path);
}

void MetalContext::init_risc_fw_context_descriptor(int num_hw_cqs, size_t worker_l1_size) {
    // env_ is assigned in MetalContext constructor. It should never be null at this point
    TT_FATAL(env_ != nullptr, "Missing MetalEnv for this MetalContext");

    // Fabric settings are used during risc init. In some cases, fabric is already running
    // and we don't want to reset the cores
    risc_fw_context_descriptor_ = std::make_shared<ContextDescriptor>(
        env_,
        this,
        num_hw_cqs,
        /*l1_small_size=*/0,
        /*trace_region_size=*/0,
        worker_l1_size,
        DispatchCoreConfig{},
        ttsl::Span<const std::uint32_t>{},
        rtoptions().get_mock_cluster_desc_path());
}

// ─── Command queue id stack ──────────────────────────────────────────────────

thread_local MetalContext::CommandQueueIdStack MetalContext::command_queue_id_stack_for_thread_;

uint8_t MetalContext::current_command_queue_id_for_thread() {
    if (!MetalContext::instance_exists(DEFAULT_CONTEXT_ID)) {
        return 0;
    }
    const auto& cq_stack = MetalContext::instance().get_command_queue_id_stack_for_thread();
    return cq_stack.empty() ? 0 : cq_stack.back();
}

MetalContext::CommandQueueIdStack& MetalContext::get_command_queue_id_stack_for_thread() {
    return MetalContext::command_queue_id_stack_for_thread_;
}
const MetalContext::CommandQueueIdStack& MetalContext::get_command_queue_id_stack_for_thread() const {
    return MetalContext::command_queue_id_stack_for_thread_;
}

bool MetalContext::is_coord_in_range(CoreCoord coord, CoreType core_type) {
    ChipId id = *get_cluster().all_chip_ids().begin();
    if (core_type == CoreType::ACTIVE_ETH || core_type == CoreType::IDLE_ETH) {
        core_type = CoreType::ETH;
    }

    CoreCoord virtual_coord = get_cluster().get_virtual_coordinate_from_logical_coordinates(id, coord, core_type);
    return get_cluster().is_ethernet_core(virtual_coord, id) || get_cluster().is_worker_core(virtual_coord, id) ||
           get_cluster().is_dram_core(virtual_coord, id) || get_cluster().is_dispatch_core(virtual_coord, id);
}

void MetalContext::on_dispatch_timeout_detected() {
    std::lock_guard<std::mutex> lock(dispatch_timeout_detection_mutex_);

    if (!dispatch_timeout_detection_processed_) {
        dispatch_timeout_detection_processed_ = true;
        log_error(tt::LogMetal, "Timeout detected");
        // Serialize Inspector RPC data if enabled
        if (rtoptions().get_serialize_inspector_on_dispatch_timeout()) {
            log_info(tt::LogMetal, "Serializing Inspector RPC data");
            Inspector::serialize_rpc();
        }

        // Execute command if specified (mostly used to call tt-triage when a timeout occurs)
        std::string command = rtoptions().get_dispatch_timeout_command_to_execute();
        if (!command.empty()) {
            log_info(tt::LogMetal, "Executing command: {}", command);

            int result = std::system(command.c_str());

            if (result != 0) {
                log_warning(
                    tt::LogMetal, "Timeout command '{}' returned non-zero exit code: {}", command, WEXITSTATUS(result));
            }
        }
    }
}

}  // namespace tt::tt_metal
