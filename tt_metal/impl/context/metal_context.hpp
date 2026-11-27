// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt_stl/indestructible.hpp>
#include <atomic>
#include <map>
#include <string>
#include <optional>
#include <vector>
#include <llrt/hal.hpp>  // Hal — full definition needed to call hal().get_*() via MetalContext
#include <llrt/rtoptions.hpp>
#include <impl/allocator/allocator_types.hpp>
#include "impl/context/chip_access.hpp"
#include "impl/device/firmware/firmware_initializer.hpp"
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include "context_types.hpp"
#include <tt-metalium/experimental/context/metal_env.hpp>
#include "hostdevcommon/common_values.hpp"
namespace tt::tt_fabric {
class ControlPlane;
}  // namespace tt::tt_fabric

namespace tt {
class Cluster;
}  // namespace tt

namespace tt::tt_metal::distributed::multihost {
class DistributedContext;
}

namespace tt::tt_metal::internal {
class ServiceCoreManager;
}  // namespace tt::tt_metal::internal

namespace tt::tt_metal {
struct ProfilerStateManager;

namespace inspector {
class Data;
}

class BuildEnvManager;
class ContextDescriptor;
class DataCollector;
class DeviceManager;
class MetalEnvImpl;
class RiscFirmwareInitializer;
class dispatch_core_manager;
class DispatchQueryManager;
class DPrintServer;
class WatcherServer;
class DispatchMemMap;
class HostTransferStats;
class NOCDebugState;

// A class to manage one-time initialization and teardown (FW, dispatch, fabric, cluster) and access to related state.
// Dispatch-independent state (Cluster) is initialized with the creation of MetalContext and accessible right after.
// Dispatch-dependent state (FW, dispatch, fabric) is initialized explicitly with a MetalContext::initialize() call, and
// only accessible after that.
class MetalContext {
public:
    MetalContext& operator=(const MetalContext&) = delete;
    MetalContext& operator=(MetalContext&& other) noexcept = delete;
    MetalContext(const MetalContext&) = delete;
    MetalContext(MetalContext&& other) noexcept = delete;

    // Access the MetalContext for a given context id.
    // The context can be created beforehand using MetalContext::create_instance(). Otherwise an exception is thrown.
    // NOTE: To maintain legacy behavior, the default context id is automatically created if not already initialized
    static MetalContext& instance(ContextId context_id = DEFAULT_CONTEXT_ID);

    // Create a MetalContext instance which will use the given MetalEnv to facilitate runtime.
    static ContextId create_instance(MetalEnv& env_to_use);

    // Destroy the MetalContext for a given context id.
    static void destroy_instance(bool check_device_count = true, ContextId context_id = DEFAULT_CONTEXT_ID);

    // Destroy all MetalContext instances.
    static void destroy_all_instances(bool check_device_count = true);

    // Check if a MetalContext for a given context id exists.
    static bool instance_exists(ContextId context_id = DEFAULT_CONTEXT_ID);

    // Whether a context created from this environment has devices open. Other environments' contexts (a mock beside a
    // board, say) do not count.
    static bool devices_open_in(const MetalEnvImpl& env_impl);

    // Deprecated thread-local command queue selection (see Push/Pop/GetCurrentCommandQueueIdForThread in host_api.hpp).
    // Returns the id on top of this thread's stack, or 0 if the stack is empty or the default context does not exist
    // (never creates a context). Only consulted when a caller omits the queue id; Metal-internal code and TTNN always
    // pass one. Removed together with the public API.
    // TODO: https://github.com/tenstorrent/tt-metal/issues/39819 (make this work for non-default contexts)
    static uint8_t current_command_queue_id_for_thread();

    // Returns the id of this instance. The ID cannot be used to uniquely identify the context.
    // IDs are recycled after instances are destroyed.
    ContextId get_context_id() const { return context_id_; }

    Cluster& get_cluster();
    llrt::RunTimeOptions& rtoptions();
    const Cluster& get_cluster() const;
    const llrt::RunTimeOptions& rtoptions() const;
    const Hal& hal() const;

    // Returns the MetalEnv instance assigned to this context.
    tt::tt_metal::MetalEnv& get_env();

    dispatch_core_manager& get_dispatch_core_manager();

    // Snapshot of the dispatch-core partition used to build the currently live
    // dispatch managers. Written only by initialize(); default-constructed
    // (WORKER, unset axis) until then. Teardown does not clear it.
    const DispatchCoreConfig& get_dispatch_core_config() const { return dispatch_core_config_; }

    // TEMPORARY:
    // Propose a complete dispatch-core config from the environment attached to
    // this context, plus optional caller preferences.
    //
    // This is not a getter for get_dispatch_core_config(). That member is the
    // snapshot stored by initialize(), describing how already-built dispatch
    // state was partitioned. This method never reads that snapshot. It
    // recomputes from live architecture, live fabric tensix config, optional
    // type/axis arguments, and the TT_METAL_GTEST_ETH_DISPATCH override
    // (explicit argument > env-var override > platform default).
    //
    // Call this when choosing the config to pass into a forthcoming
    // initialize() / device open: no usable snapshot exists yet, or the caller
    // is proposing a new partition. Call get_dispatch_core_config() when asking
    // how live dispatch managers were built.
    //
    // The two agree only after initialize() has run and the last initialize
    // used exactly what this method would produce from the same inputs now.
    // They differ when initialize has not run, when initialize was given an
    // explicit non-default that the no-argument call would not pick, or when
    // fabric tensix config changed after the snapshot was stored.
    //
    // initialize() itself is not this method: it keeps the incoming type and
    // only fills an unset axis. Calling resolve after initialize does not
    // refresh the snapshot; it re-runs default policy against the live env.
    //
    // Temporary. Dispatch config is still a parameter to initialize() because
    // MetalContext has no construct-with-settings step. The intended end state
    // is to resolve (or accept an already-complete config) when the
    // environment is set up, after fabric config is known, and to store that
    // result for the context lifetime. This helper should then go away;
    // remaining callers query the snapshot.
    DispatchCoreConfig resolve_dispatch_core_config(
        std::optional<DispatchCoreType> type = std::nullopt, std::optional<DispatchCoreAxis> axis = std::nullopt) const;
    internal::ServiceCoreManager& get_service_core_manager();
    DispatchQueryManager& get_dispatch_query_manager();

    const DispatchMemMap& dispatch_mem_map() const;  // DispatchMemMap for the core type we're dispatching on.

    inspector::Data* get_inspector_data() const {
        return inspector_data_.get();
    }
    std::unique_ptr<DPrintServer>& dprint_server() { return dprint_server_; }
    std::unique_ptr<WatcherServer>& watcher_server() { return watcher_server_; }

    std::unique_ptr<ProfilerStateManager>& profiler_state_manager() { return profiler_state_manager_; }
    std::unique_ptr<DataCollector>& data_collector() { return data_collector_; }
    // Lives as long as the context; teardown logs and clears it.
    HostTransferStats& host_transfer_stats() { return *host_transfer_stats_; }
    std::unique_ptr<DeviceManager>& device_manager() { return device_manager_; }
    bool is_device_manager_initialized() const { return device_manager_ != nullptr; }

    std::unique_ptr<NOCDebugState>& noc_debug_state() { return noc_debug_state_; }

    BuildEnvManager& build_env_manager() { return *build_env_manager_; }

    void initialize_device_manager(
        const std::vector<ChipId>& device_ids,
        uint8_t num_hw_cqs,
        size_t l1_small_size,
        size_t trace_region_size,
        const tt_metal::DispatchCoreConfig& dispatch_core_config,
        ttsl::Span<const std::uint32_t> l1_bank_remap = {},
        size_t worker_l1_size = DEFAULT_WORKER_L1_SIZE,
        bool init_profiler = true,
        bool initialize_fabric_and_dispatch_fw = true);

    void initialize(
        const DispatchCoreConfig& dispatch_core_config,
        uint8_t num_hw_cqs,
        const BankMapping& l1_bank_remap,
        size_t worker_l1_size,
        bool minimal = false);
    void teardown();

    // Ask how this context reaches its chips from its next initialize() on (chip_access.hpp). A request only: a
    // context with open devices keeps the access it has. Not every request for None is granted, see
    // decide_chip_access(). Asking for Live while devices opened without chip access are still open is fatal; with
    // none open, a context without chip access is torn down at once. Not safe against a device open or close on
    // another thread: call it from the thread that opens the devices.
    void request_chip_access(ChipAccess access);
    // The same for the default context: a request made before it exists is kept for it, whether legacy callers
    // create it implicitly by their first use (as with experimental::configure_mock_mode()) or create_instance()
    // creates it from a MetalEnv.
    static void request_default_chip_access(ChipAccess access);
    // How many initializations of this context asked for no chip access and kept it (Live), by reason. Each reason
    // is also logged as a warning the first time.
    const std::map<std::string, size_t>& chip_access_fallbacks() const { return chip_access_fallbacks_; }
    // Why an open with these runtime options keeps chip access although None was asked for, or nullptr if it does
    // not need the chip. The whole list of reasons is here; a test can ask it for any options without a device.
    static const char* reason_to_keep_chip_access(
        bool mock_or_emulated, bool more_than_one_rank, const llrt::RunTimeOptions& rtoptions);

    // Set fast dispatch mode and automatically reinitialize dispatch managers
    // This ensures dispatch/compute core allocations stay in sync with the mode
    void set_fast_dispatch_mode(bool enable);

    // Delegates to MetalEnv assigned to this context
    void initialize_control_plane();
    tt::tt_fabric::ControlPlane& get_control_plane();
    distributed::SystemMesh& get_system_mesh();

    const distributed::multihost::DistributedContext& global_distributed_context();
    // TODO (https://github.com/tenstorrent/tt-metal/issues/42994): Misleading name — this returns the sub-context
    // communicator (post MPI_Comm_split), NOT the full MPI_COMM_WORLD. Rename or remove in favor of
    // get_distributed_context_ptr() and DistributedContext::get_world_context().
    const distributed::multihost::DistributedContext& full_world_distributed_context() const;
    std::shared_ptr<distributed::multihost::DistributedContext> get_distributed_context_ptr();

    // Fabric Settings
    void set_custom_fabric_topology(
        const std::string& mesh_graph_desc_file,
        const std::map<tt_fabric::FabricNodeId, ChipId>& logical_mesh_chip_id_to_physical_chip_id_mapping);
    void set_default_fabric_topology();
    void set_fabric_config(
        tt_fabric::FabricConfig fabric_config,
        tt_fabric::FabricReliabilityMode reliability_mode =
            tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        std::optional<uint8_t> num_routing_planes = std::nullopt,
        tt_fabric::FabricTensixConfig fabric_tensix_config = tt_fabric::FabricTensixConfig::DISABLED,
        tt_fabric::FabricUDMMode fabric_udm_mode = tt_fabric::FabricUDMMode::DISABLED,
        tt_fabric::FabricManagerMode fabric_manager = tt_fabric::FabricManagerMode::DEFAULT,
        tt_fabric::FabricRouterConfig router_config = tt_fabric::FabricRouterConfig{});
    void initialize_fabric_config();
    void initialize_fabric_tensix_datamover_config();
    tt_fabric::FabricConfig get_fabric_config() const;
    tt_fabric::FabricReliabilityMode get_fabric_reliability_mode() const;
    const tt_fabric::FabricRouterConfig& get_fabric_router_config() const;

    tt_fabric::FabricTensixConfig get_fabric_tensix_config() const;

    tt_fabric::FabricUDMMode get_fabric_udm_mode() const;

    tt_fabric::FabricManagerMode get_fabric_manager() const;

    // This is used to track the current thread's command queue id stack
    using CommandQueueIdStack = std::vector<uint8_t>;
    CommandQueueIdStack& get_command_queue_id_stack_for_thread();
    const CommandQueueIdStack& get_command_queue_id_stack_for_thread() const;

    // Utilities
    bool is_coord_in_range(CoreCoord coord, CoreType core_type);

    // Hang detection
    void on_dispatch_timeout_detected();

    // Set when a Tensix BRISC is found with a halt record. Until the next init, halt checks throw at once and device
    // close skips dispatch teardown.
    bool l1_ecc_halt_detected() const { return l1_ecc_halt_detected_.load(std::memory_order_acquire); }
    // How this context reaches its chips (chip_access.hpp). Set by initialize(), constant until the teardown.
    ChipAccess chip_access() const { return chip_access_.load(std::memory_order_acquire); }
    void set_l1_ecc_halt_detected(bool detected) { l1_ecc_halt_detected_.store(detected, std::memory_order_release); }

private:
    friend class ttsl::Indestructible<MetalContext>;

    // Construct MetalContext to use the given MetalEnv and assign it context id. The MetalEnv must not be
    // destroyed while its associated MetalContext instance is alive.
    MetalContext(ContextId context_id, tt::tt_metal::MetalEnv& metal_env);
    ~MetalContext();

    // This will create a MetalContext instance and create a default MetalEnv owned by the context.
    // Usually the MetalEnv is owned by the user, but in this case of legacy behaviour, the context will own it.
    // Caller holds the g_instance mutex.
    static ContextId create_default_instance_implicit_locked();

    // Register handlers -- caller already holds the instance lock
    static void register_handlers_locked();

    // Reinitialize dispatch managers when transitioning dispatch modes (SD<->FD)
    // This updates cached dispatch/compute core allocations to match current dispatch mode
    void reinitialize_dispatch_managers();
    void teardown_dispatch_state();

    void init_context_descriptor(int num_hw_cqs, size_t l1_small_size, size_t trace_region_size, size_t worker_l1_size);
    void init_risc_fw_context_descriptor(int num_hw_cqs, size_t worker_l1_size);

    // The requested chip access, or Live where this open needs the chip (reason_to_keep_chip_access()); such a
    // refused request is counted (chip_access_fallbacks_). Fabric is no such reason: without chip access its routers
    // are built and queued, not launched (FabricFirmwareInitializer::init).
    ChipAccess decide_chip_access();
    // teardown() for the scope guards of a failed open without chip access, which run in a destructor: it does not
    // throw, and leaves the context not initialized whatever teardown() did.
    void teardown_failed_open() noexcept;
    bool devices_open() const;

    bool initialized_ = false;
    bool force_reinit_ = false;
    std::atomic<ChipAccess> chip_access_{ChipAccess::Live};
    std::atomic<ChipAccess> chip_access_request_{ChipAccess::Live};
    std::map<std::string, size_t> chip_access_fallbacks_;

    uint8_t num_hw_cqs_ = 0;
    BankMapping l1_bank_remap_;
    DispatchCoreConfig dispatch_core_config_;
    size_t worker_l1_size_ = 0;
    size_t worker_l1_unreserved_start_ = 0;
    size_t fw_compile_hash_ = 0;  // To check if FW recompilation is needed

    // Mutex to protect control_plane_ for thread-safe access
    std::mutex control_plane_mutex_;

    // Mutex to protect timeout detection for thread-safe access
    std::mutex dispatch_timeout_detection_mutex_;
    bool dispatch_timeout_detection_processed_ = false;

    std::atomic<bool> l1_ecc_halt_detected_{false};

    // The MetalEnv is normally owned by the user
    // For the legacy code, we will initialize it in the MetalContext constructor and own the env
    // This means MetalContext will delete the env in the MetalContext destructor.
    tt::tt_metal::MetalEnv* env_;
    bool env_owned_ = false;
    ContextId context_id_;

    // Declared before the other components so it is destroyed after them: their teardown may still read build envs.
    // Not reset by teardown(); build envs persist across re-initialization of this context.
    std::unique_ptr<BuildEnvManager> build_env_manager_;

    std::unique_ptr<internal::ServiceCoreManager> service_core_manager_;
    std::unique_ptr<dispatch_core_manager> dispatch_core_manager_;
    std::unique_ptr<DispatchQueryManager> dispatch_query_manager_;
    std::unique_ptr<inspector::Data> inspector_data_;
    std::unique_ptr<DPrintServer> dprint_server_;
    std::unique_ptr<WatcherServer> watcher_server_;
    std::unique_ptr<ProfilerStateManager> profiler_state_manager_;
    std::unique_ptr<DataCollector> data_collector_;
    std::unique_ptr<HostTransferStats> host_transfer_stats_;
    std::unique_ptr<DeviceManager> device_manager_;
    std::unique_ptr<NOCDebugState> noc_debug_state_;
    // The context descriptor used for runtime components.
    std::shared_ptr<ContextDescriptor> context_descriptor_;
    // The context descriptor used for risc firmware only. L1/trace size/fabric settings were not known
    // at the time of creating this descriptor.
    std::shared_ptr<ContextDescriptor> risc_fw_context_descriptor_;
    std::unique_ptr<RiscFirmwareInitializer> risc_firmware_initializer_;
    std::unordered_set<InitializerKey> risc_fw_init_done_;

    std::unique_ptr<DispatchMemMap> dispatch_mem_map_;

    // We are using a thread_local to allow each thread to have its own command queue id stack.
    // This not only allows consumers to set active command queue for a thread
    // but to also easily push/pop ids to temporarily change the current cq id.
    static thread_local CommandQueueIdStack command_queue_id_stack_for_thread_;
};

}  // namespace tt::tt_metal
