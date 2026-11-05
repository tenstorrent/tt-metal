// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Run Time Options
//
// Reads env vars and sets up a global object which contains run time
// configuration options (such as debug logging)
//

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>
#include "llrt/hal_proc_set.hpp"  // HalProcessorSet — internal, no full Hal singleton
#include "tt_target_device.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>  // For DispatchCoreConfig
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include "hostdevcommon/fabric_telemetry_msgs.h"

// Forward declarations — full definitions not needed in this header
namespace tt::tt_metal {
class Hal;
enum class KernelBuildOptLevel : uint8_t;
}  // namespace tt::tt_metal

namespace tt::tt_fabric {
class ControlPlane;
}  // namespace tt::tt_fabric

namespace tt::tt_metal::distributed {
class SystemMesh;
}  // namespace tt::tt_metal::distributed

namespace tt::llrt {
// Forward declaration - full definition in rtoptions.cpp
enum class EnvVarID;

enum class BriscFirmwareVariant : uint8_t { Default, Blaze };

inline std::string g_root_dir;
inline std::once_flag g_root_once;

// Enumerates the debug features that can be enabled at runtime. These features allow for
// fine-grained control over targeted cores, chips, harts, etc.
enum RunTimeDebugFeatures {
    RunTimeDebugFeatureDprint,
    RunTimeDebugFeatureReadDebugDelay,
    RunTimeDebugFeatureWriteDebugDelay,
    RunTimeDebugFeatureAtomicDebugDelay,
    RunTimeDebugFeatureEnableL1DataCache,
    // NOTE: Update RunTimeDebugFeatureNames if adding new features
    RunTimeDebugFeatureCount
};

// Enumerates a class of cores to enable features on at runtime.
enum RunTimeDebugClass {
    RunTimeDebugClassNoneSpecified,
    RunTimeDebugClassWorker,
    RunTimeDebugClassDispatch,
    RunTimeDebugClassAll,
    RunTimeDebugClassCount
};

extern const char* RunTimeDebugFeatureNames[RunTimeDebugFeatureCount];
extern const char* RunTimeDebugClassNames[RunTimeDebugClassCount];

// TargetSelection stores the targets for a given debug feature. I.e. for which chips, cores, harts
// to enable the feature.
struct TargetSelection {
    std::map<CoreType, std::vector<tt::tt_metal::CoreCoord>> cores;
    std::map<CoreType, int> all_cores;
    bool enabled{};
    std::vector<int> chip_ids;
    std::vector<tt_fabric::FabricNodeId> node_ids;  // Resolved to chip IDs in resolve_fabric_node_ids_to_chip_ids
    // System mesh coordinates (row, col) in the global mesh grid.
    // Resolved to chip IDs in resolve_mesh_coords_to_chip_ids.
    std::vector<std::pair<uint32_t, uint32_t>> mesh_coords;
    bool all_chips = false;
    tt_metal::HalProcessorSet processors;
    std::string file_name;  // File name to write output to.
    bool one_file_per_risc = false;
    bool prepend_device_core_risc{};
    bool tag_firmware{};  // Start each line that firmware printed with "[FW] ".
};

struct WatcherSettings {
    std::atomic<bool> enabled = false;
    std::atomic<bool> dump_all = false;
    std::atomic<bool> append = false;
    std::atomic<bool> auto_unpause = false;
    std::atomic<bool> noinline = false;
    bool phys_coords = false;
    bool text_start = false;
    bool skip_logging = false;
    bool noc_sanitize_linked_transaction = false;
    std::atomic<int> interval_ms = 0;
};

struct InspectorSettings {
    bool enabled = true;
    bool initialization_is_important = false;
    bool warn_on_write_exceptions = true;
    std::filesystem::path log_path;
    std::string rpc_server_host = "localhost";
    uint16_t rpc_server_port = 50051;
    bool rpc_server_enabled = true;
    bool serialize_on_dispatch_timeout = true;
    bool capture_tensor_specs = true;
    bool log_runtime_entries = false;
    bool log_mesh_buffers = false;
    bool log_mesh_sockets = false;
};

template <typename T>
struct FabricTelemetrySelection {
    bool monitor_all = true;
    std::unordered_set<T> ids;

    bool matches(T value) const { return monitor_all || ids.count(value) > 0; }

    void set_monitor_all(bool value) {
        monitor_all = value;
        if (monitor_all) {
            ids.clear();
        }
    }
};

struct FabricTelemetrySettings {
    static constexpr uint8_t kAllStatsMask =
        static_cast<uint8_t>(DynamicStatistics::ROUTER_STATE) | static_cast<uint8_t>(DynamicStatistics::BANDWIDTH) |
        static_cast<uint8_t>(DynamicStatistics::HEARTBEAT_TX) | static_cast<uint8_t>(DynamicStatistics::HEARTBEAT_RX);

    bool enabled = false;
    FabricTelemetrySelection<uint32_t> chips;
    FabricTelemetrySelection<uint32_t> channels;
    FabricTelemetrySelection<uint32_t> eriscs;
    uint8_t stats_mask = kAllStatsMask;
    bool is_telemetry_enabled(uint32_t phys_chip_id, uint32_t channel_id, uint32_t risc_id) const {
        return chips.matches(phys_chip_id) && channels.matches(channel_id) && eriscs.matches(risc_id);
    }
};

struct SanitizerSettings {
    bool enabled = false;

    std::optional<bool> pedantic = std::nullopt;
    std::optional<bool> warn = std::nullopt;
    std::optional<bool> error = std::nullopt;

    // default off after sanitizer becomes stable.
    std::optional<bool> info = std::nullopt;
    std::optional<bool> fault = std::nullopt;

    // llk developer special mode.
    std::optional<bool> internal = std::nullopt;
};

// Not a limit: the value TT_METAL_TDP_LIMIT_WATTS carries to ask for the board default back rather
// than a specific limit. Firmware only accepts limits in [50, 500] W, so zero is free to mean this.
inline constexpr uint32_t TDP_LIMIT_RESTORE_DEFAULT_SENTINEL = 0;

// Streaming profiler sizing defaults and bounds (TT_METAL_STREAMING_PROFILER_*). Sizes stay under 4 GiB
// because the device addresses them with 32-bit offsets.
inline constexpr uint32_t STREAMING_PROFILER_SPOOL_MB_DEFAULT = 128;
inline constexpr uint32_t STREAMING_PROFILER_SPOOL_MB_MAX = 4095;
inline constexpr uint32_t STREAMING_PROFILER_FIFO_MB_DEFAULT = 128;
inline constexpr uint32_t STREAMING_PROFILER_FIFO_MB_MAX = 2048;  // FIFO size must be a power of two

class RunTimeOptions {
    std::string root_dir;

    bool is_cache_dir_env_var_set = false;
    std::string cache_dir_;

    std::string logs_dir_ = (std::filesystem::current_path() / "").string();

    bool is_kernel_dir_env_var_set = false;
    std::string kernel_dir;
    std::string system_kernel_dir;

    bool is_core_grid_override_todeprecate_env_var_set = false;
    std::string core_grid_override_todeprecate;

    bool is_custom_fabric_mesh_graph_desc_path_set = false;
    std::string custom_fabric_mesh_graph_desc_path;

    tt::tt_fabric::MeshId fabric_mesh_id{0};
    tt::tt_fabric::MeshHostRankId fabric_mesh_host_rank{tt::tt_fabric::MESH_HOST_RANK_UNSET};

    // Path to a Factory System Descriptor (FSD): the "as-built"/expected description of the cluster's
    // topology, as opposed to the Physical System Descriptor (PSD) that tooling discovers live from the
    // running hardware. Users supply it via `tt-run --factory-system-descriptor <path>`, which is
    // plumbed to every rank as the TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH env var (env/RTOptions is the
    // single source of truth for the path). It lets rank-binding generation map against the known-good
    // factory topology instead of relying on live discovery, which is slow and can misbehave on
    // partially reachable or degraded clusters. When provided, it also lets Fabric 2.0 statically
    // reroute traffic around broken links.
    // See https://github.com/tenstorrent/tt-metal/issues/52859 for the design and rollout.
    std::string factory_system_descriptor_path;

    bool build_map_enabled = false;

    WatcherSettings watcher_settings;
    bool record_noc_transfer_data = false;

    InspectorSettings inspector_settings;

    bool lightweight_kernel_asserts = false;

    bool enable_llk_asserts = false;

    bool disable_sfploadmacro = false;

    // Fabric profiling settings
    struct FabricProfilingSettings {
        bool enable_rx_ch_fwd = false;
    } fabric_profiling_settings;

    TargetSelection feature_targets[RunTimeDebugFeatureCount];

    std::atomic<bool> test_mode_enabled = false;

    bool profiler_enabled = false;
    bool profile_dispatch_cores = false;
    bool profile_idle_eth_cores = false;
    bool profiler_sync_enabled = false;
    bool profiler_mid_run_dump = false;
    bool profiler_trace_profiler = false;
    bool profiler_trace_tracking = false;
    bool profiler_cpp_post_process = false;
    bool profiler_sum = false;
    bool profiler_accumulate = false;
    bool profiler_buffer_usage_enabled = false;
    bool profiler_noc_events_enabled = false;
    bool streaming_profiler_sync_events_enabled = false;
    bool streaming_profiler_sync_check_enabled = false;
    bool streaming_profiler_inline_enabled = true;
    // Streaming device profiler. Mutually exclusive with profiler_enabled (the legacy profiler):
    // the two device producers overlay the same L1 profiler region and the two hosts would both drive it.
    bool streaming_profiler_enabled = false;
    uint32_t profiler_perf_counter_mode = 0;
    bool profiler_dram_counters_enabled = false;
    bool profiler_dram_counters_calibrate = true;
    bool profiler_eth_counters_enabled = false;
    bool profiler_eth_counters_calibrate = true;
    bool profiler_riscv_pmc_enabled = false;
    uint32_t profiler_riscv_pmc_event3 = 0;
    uint32_t profiler_riscv_pmc_event4 = 0;
    uint32_t profiler_riscv_pmc_dm_event3 = 0;
    uint32_t profiler_riscv_pmc_dm_event4 = 0;
    uint32_t profiler_riscv_pmc_dm_event5 = 0;
    uint32_t profiler_riscv_pmc_dm_event6 = 0;
    uint32_t profiler_noc_counters_groups = 0;
    uint32_t profiler_router_counters_mask = 0;
    std::string profiler_noc_events_report_path;
    bool profiler_disable_dump_to_files = false;
    bool profiler_disable_push_to_tracy = false;
    std::optional<uint32_t> profiler_program_support_count = std::nullopt;
    bool streaming_profiler_tracy_enabled = false;
    uint32_t streaming_profiler_spool_mb = STREAMING_PROFILER_SPOOL_MB_DEFAULT;
    uint32_t streaming_profiler_fifo_mb = STREAMING_PROFILER_FIFO_MB_DEFAULT;
    std::string streaming_profiler_ops_csv_path;
    std::string streaming_profiler_zone_csv_path;
    bool experimental_noc_debug_dump_enabled = false;
    // Tuning for the NOC-debug-dump background thread (see ProfilerStateManager::start_debug_dump_thread).
    std::chrono::milliseconds noc_debug_poll_interval{500};
    std::chrono::milliseconds noc_debug_full_read_interval{4000};
    std::chrono::milliseconds noc_debug_watermark_margin{3000};

    bool checkpoint_enabled = false;

    bool null_kernels = false;
    // Kernels should return early, skipping the rest of the kernel. Kernels
    // should remain the same size as normal, unlike with null_kernels.
    bool kernels_early_return = false;

    // Temporary: rdcycle DFB init timing in device firmware. Deprecate once profiler covers this.
    bool measure_dfb_init_time_enabled = false;

    bool clear_l1 = false;
    bool clear_dram = false;

    size_t pinned_memory_cache_limit_bytes = 4ULL * 1024 * 1024 * 1024;

    // Firmware throttler TDP limit [W] to apply when the cluster opens, or the restore sentinel.
    std::optional<uint32_t> tdp_limit_watts;

    bool skip_loading_fw = false;

    bool jit_analytics_enabled = false;
    // TT_METAL_RISCV_DEBUG_INFO when set; unset, get_riscv_debug_info_enabled() picks the default.
    std::optional<bool> riscv_debug_info_override;
    uint32_t watcher_debug_delay = 0;

    bool validate_kernel_binaries = false;
    unsigned num_hw_cqs = 1;

    bool using_slow_dispatch = false;

    bool enable_dispatch_data_collection = false;

    bool enable_host_transfer_stats = false;

    // Generate the fabric manifest
    bool generate_fabric_manifest = false;

    // HW can clear Blackhole's L1 data cache psuedo-randomly once every 128 transactions
    // This option will enable this feature to help flush out whether there is a missing cache invalidation
    bool enable_hw_cache_invalidation = false;

    std::optional<tt_metal::DispatchCoreType> dispatch_core_type_override;

    // Quasar interim path: dispatch cores from core descriptor YAML (Tensix grid) instead of soc dispatch-engine tiles.
    bool use_quasar_tensix_dispatch_cores = false;

    // Quasar: dispatch engines signal workers over the NOC rather than through FDS (TT_METAL_DISABLE_FDS).
    // Temporary, for ttsim: remove once ttsim supports FDS.
    bool disable_fds = false;

    std::string noc_att_map_;
    bool noc_att_specified_ = false;

    std::filesystem::path simulator_path = "";
    std::string emu_server;
    std::vector<std::string> emu_soc_desc_paths;
    std::string emu_cluster_desc_path;
    std::string grendel_jtag_server;
    std::string grendel_jtag_soc_desc_path;
    std::string grendel_jtag_transport = "jtag2axi_v2";
    uint32_t grendel_jtag_chiplet = 0;

    bool fast_dispatch = true;

    bool skip_eth_cores_with_retrain = false;

    // Relaxed ordering on BH allows loads to bypass stores when going to separate addresses
    // e.g. Store A followed by Load A will be unchanges but Store A followed by Load B may return B before A is written
    // This option will disable the relaxed ordering
    bool disable_relaxed_memory_ordering = false;

    // Blackhole silicon: BRISC halts on an L1 ECC error and the host reports it.
    bool disable_l1_ecc_halt = false;

    // Enable instruction gathering in Tensix core.
    bool enable_gathering = false;

    // Buffer in DRAM to store various ARC processor samples. Feature not ready yet
    uint32_t arc_debug_buffer_size = 0;

    // Force disables using DMA for reads and writes
    std::atomic<bool> disable_dma_ops = false;

    // Forces MetalContext re-init on Device creation. Workaround for upstream issues that require re-init each time
    // (#25048) TODO: Once all of init is moved to MetalContext, investigate removing this option.
    bool force_context_reinit = false;
    // Comma-separated list of device IDs to make visible to the runtime
    std::string visible_devices;

    // Sets the architecture name (only necessary during simulation)
    std::string arch_name;

    // Forces Tracy profiler pushes during execution for real-time profiling
    bool tracy_mid_run_push = false;

    // presence-based override to force-disable fabric 2-ERISC regardless of defaults
    bool disable_fabric_2_erisc_mode = false;

    // Carry inter-mesh fabric traffic on VC0, with no VC1 (TT_METAL_FABRIC_DISABLE_INTERMESH_VC)
    bool disable_fabric_intermesh_vc = false;

    // feature flag to enable 2-erisc mode on Blackhole (general, not fabric-specific)
    bool enable_2_erisc_mode = true;
    bool simulation_backend_is_ttsim = false;  // the connected simulator runs ttsim (set by the cluster)

    // Only Blackhole acts on this; resolved down when base FW predates debug_buf_t::scratchpad.
    bool eth_ptp_trace = true;

    // Tri-state override for Blackhole DRAM programmable cores in the HAL:
    //   nullopt = auto-detect (firmware + topology), the default
    //   true    = force enable (TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=1)
    //   false   = force disable (TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0)
    std::optional<bool> blackhole_dram_programmable_cores_override;

    // The only Blackhole DRAM cores metal takes for its kernels, as (bank, noc) seats (TT_METAL_DRAM_KERNEL_SEATS).
    // Empty: metal takes every DRAM core it can program.
    std::vector<std::pair<uint32_t, uint32_t>> dram_kernel_seats;

    // Log kernels compilation commands
    bool log_kernels_compilation_commands = false;

    // Enable fabric performance telemetry
    bool enable_fabric_bw_telemetry = false;

    /// When true, topology mapping prefers the SAT backend (same rule as TT_TOPOLOGY_SOLVER_ENGINE / Auto in
    /// solve_topology_mapping). Set from env at RunTimeOptions construction.
    bool topology_mapping_use_sat_engine_ = false;

    // Enable channel trimming resource usage capture
    bool enable_channel_trimming_capture = false;

    // Fabric routers log each channel's progress to L1
    bool enable_fabric_channel_progress_log = false;

    // Path to channel trimming profile YAML for import-driven router construction
    std::string fabric_trimming_profile_path;

    // Path to channel trimming global override YAML
    std::string fabric_trimming_override_path;

    // Enable fabric VC2 (neighbour exchange, single-hop)
    bool enable_fabric_vc2 = false;

    // EXPERIMENTAL (Blackhole): bypass the Ethernet RX FEC decoder on fabric links while the fabric runs
    bool fabric_eth_fec_decoder_bypass = false;

    // Add a host_rdma sender channel to every fabric router's VC0 (host-initiated RDMA)
    bool enable_fabric_host_rdma = false;

    // EXPERIMENTAL: Enable VC1 inter-mesh pass-through routing (A->B->C). Not deadlock-safe.
    bool enable_fabric_mesh_pass_through = false;

    // EXPERIMENTAL: Build fabric routers from the fabric graph instead of the stock builder
    bool fabric_graph_builder = false;

    bool fabric_inter_domain = false;
    std::set<uint32_t> fabric_inter_domain_down_planes;

    // Enable fabric telemetry
    bool enable_fabric_telemetry = false;
    FabricTelemetrySettings fabric_telemetry_settings;

    // Mock cluster initialization using a provided cluster descriptor
    std::string mock_cluster_desc_path;

    // SoC descriptor of the emulated chip; empty means the architecture's default descriptor
    std::string emule_soc_desc_path;
    // TT_METAL_EMULE_MODE is set; the target is Emule unless TT_METAL_SIMULATOR is set too
    bool emule_mode_requested = false;

    // Cluster id handed to UMD topology discovery; unset means UMD uses the OS hostname
    std::optional<std::string> cluster_id;

    // Consolidated target device selection
    TargetDevice runtime_target_device_ = TargetDevice::Silicon;
    // Timeout duration for operations in seconds (0 = off)
    std::atomic<float> timeout_duration_for_operations = 0.0f;
    // Command to run when a dispatch timeout occurs
    std::string dispatch_timeout_command_to_execute;
    // Dispatch kernel progress update period in milliseconds (default 100ms)
    uint32_t dispatch_progress_update_ms = 100;

    // Disable dispatch telemetry
    bool dispatch_telemetry_disabled = false;

    // TT_METAL_WORKLOAD_FAN_OUT: write all devices in one parallel_for on the dispatch pool
    bool workload_fan_out = false;

    // Using MGD 2.0 syntax for mesh graph descriptor
    bool use_mesh_graph_descriptor_2_0 = false;

    // Reliability mode override parsed from environment (RELIABILITY_MODE)
    std::optional<tt::tt_fabric::FabricReliabilityMode> reliability_mode = std::nullopt;

    // Force JIT compile even if dependencies are up to date
    bool force_jit_compile = false;

    // Store command queues in device DRAM
    bool dram_backed_cq_env_var_set = false;
    bool dram_backed_cq = false;

    // Bypass FD CQ payload copies for simulator tensor preloads (TT_METAL_SIMULATOR_DIRECT_TENSOR_WRITES=1)
    bool simulator_direct_tensor_writes = false;

    // Serve simulation devices over sockets for a debug tool to attach; enable with TT_METAL_SIMULATOR_SERVE_OVER_SOCKETS=1.
    bool simulator_serve_over_sockets = false;

    // Use the DRAM size the soc descriptor declares on the emulator models that back less
    // (TT_METAL_SIMULATOR_DRAM_UNCAPPED=1).
    bool simulator_dram_uncapped = false;

    // NOC API version for Quasar
    uint32_t quasar_noc_api_version = 2;

    // To be used for NUMA node based thread binding
    bool numa_based_affinity = false;

    // Fabric pre-router-sync barrier timeout configuration (in milliseconds)
    // If not set, fabric code will use its own default
    std::optional<uint32_t> fabric_pre_router_sync_barrier_timeout_ms = std::nullopt;

    // User override for fabric kernel compiler optimization level
    // If not set, automatic selection is used (O3 when VC1 inactive, Os when VC1 active)
    std::optional<tt_metal::KernelBuildOptLevel> fabric_kernel_opt_level = std::nullopt;

    // Dump JIT build commands to stdout for debugging
    bool dump_build_commands = false;

    // Disable use of pre-compiled firmware and fall back to JIT compilation.
    bool disable_precompiled_fw = false;

    // BRISC firmware variant selected by TT_METAL_FW_SRC_BRISC.
    BriscFirmwareVariant brisc_firmware_variant = BriscFirmwareVariant::Default;
    std::string brisc_firmware_header;

    // Time (in microseconds) between DEVICE_PRINT dispatch stall-detection passes
    // and full-dispatch passes on dispatch_s.
    uint32_t device_print_dispatch_stall_us = 50;
    uint32_t device_print_dispatch_full_us = 100000;  // 100 ms

    // Override for the dispatch_s DEVICE_PRINT dispatch L1 cache buffer size, in bytes.
    // 0 means "use the per-arch default" (DispatchMemMap::dispatch_s_device_print_l1_cache_size()).
    // Bump this if dispatch_s logs that it self-disabled because the buffer was too small.
    uint32_t device_print_dispatch_l1_cache_bytes = 0;

    // Enable hybrid lockstep + per-core L1 allocator mode
    bool allocator_mode_hybrid = false;
    bool socket_coowners_mirror = false;

    struct TraceAllocationOptions {
        bool tracking_enabled = false;
        bool diagnostics_enabled = false;
        bool skip_program_cache = false;
    };

    static const TraceAllocationOptions& get_trace_allocation_options();

    bool shm_tracking_disabled = true;
    bool shm_verbose = false;

    SanitizerSettings sanitizer_settings;

public:
    RunTimeOptions();
    RunTimeOptions(const RunTimeOptions&) = delete;
    RunTimeOptions& operator=(const RunTimeOptions&) = delete;

    static void set_root_dir(const std::string& root_dir);
    const std::string& get_root_dir() const;

    bool is_cache_dir_specified() const { return this->is_cache_dir_env_var_set; }
    const std::string& get_cache_dir() const;

    // Returns the logs directory for generated output (dprint, watcher, profiler, etc.)
    // Uses TT_METAL_LOGS_PATH if set, otherwise defaults to current working directory
    const std::string& get_logs_dir() const;

    bool is_kernel_dir_specified() const { return this->is_kernel_dir_env_var_set; }
    const std::string& get_kernel_dir() const;
    // Location where kernels are installed via package manager.
    const std::string& get_system_kernel_dir() const;

    bool is_core_grid_override_todeprecate() const { return this->is_core_grid_override_todeprecate_env_var_set; }
    const std::string& get_core_grid_override_todeprecate() const;

    bool get_build_map_enabled() const { return build_map_enabled; }

    // Info from watcher environment variables, setters included so that user
    // can override with a SW call.
    bool get_watcher_enabled() const { return watcher_settings.enabled.load(std::memory_order_relaxed); }
    void set_watcher_enabled(bool enabled) { watcher_settings.enabled.store(enabled, std::memory_order_relaxed); }
    // Return a hash string of which watcher features are enabled
    std::string get_watcher_hash() const;
    std::string get_sanitizer_hash() const;
    int get_watcher_interval() const { return watcher_settings.interval_ms.load(std::memory_order_relaxed); }
    void set_watcher_interval(int interval_ms) {
        watcher_settings.interval_ms.store(interval_ms, std::memory_order_relaxed);
    }
    bool get_watcher_dump_all() const { return watcher_settings.dump_all.load(std::memory_order_relaxed); }
    void set_watcher_dump_all(bool dump_all) { watcher_settings.dump_all.store(dump_all, std::memory_order_relaxed); }
    bool get_watcher_append() const { return watcher_settings.append.load(std::memory_order_relaxed); }
    void set_watcher_append(bool append) { watcher_settings.append.store(append, std::memory_order_relaxed); }
    bool get_watcher_auto_unpause() const { return watcher_settings.auto_unpause.load(std::memory_order_relaxed); }
    void set_watcher_auto_unpause(bool auto_unpause) {
        watcher_settings.auto_unpause.store(auto_unpause, std::memory_order_relaxed);
    }
    bool get_watcher_noinline() const { return watcher_settings.noinline.load(std::memory_order_relaxed); }
    void set_watcher_noinline(bool noinline) { watcher_settings.noinline.store(noinline, std::memory_order_relaxed); }
    bool get_watcher_phys_coords() const { return watcher_settings.phys_coords; }
    void set_watcher_phys_coords(bool phys_coords) { watcher_settings.phys_coords = phys_coords; }
    bool get_watcher_text_start() const { return watcher_settings.text_start; }
    void set_watcher_text_start(bool text_start) { watcher_settings.text_start = text_start; }
    bool get_watcher_skip_logging() const { return watcher_settings.skip_logging; }
    void set_watcher_skip_logging(bool skip_logging) { watcher_settings.skip_logging = skip_logging; }
    bool get_inspector_rpc_server_enabled() const { return inspector_settings.rpc_server_enabled; }
    const std::string& get_inspector_rpc_server_host() const { return inspector_settings.rpc_server_host; }
    uint16_t get_inspector_rpc_server_port() const { return inspector_settings.rpc_server_port; }
    bool get_serialize_inspector_on_dispatch_timeout() const {
        return inspector_settings.serialize_on_dispatch_timeout;
    }
    bool get_watcher_noc_sanitize_linked_transaction() const {
        return watcher_settings.noc_sanitize_linked_transaction;
    }
    void set_watcher_noc_sanitize_linked_transaction(bool enabled) {
        watcher_settings.noc_sanitize_linked_transaction = enabled;
    }
    const std::set<std::string>& get_watcher_disabled_features() const { return watcher_disabled_features; }
    bool watcher_status_disabled() const { return watcher_feature_disabled(watcher_waypoint_str); }
    bool watcher_assert_disabled() const { return watcher_feature_disabled(watcher_assert_str); }
    bool watcher_pause_disabled() const { return watcher_feature_disabled(watcher_pause_str); }
    bool watcher_ring_buffer_disabled() const { return watcher_feature_disabled(watcher_ring_buffer_str); }
    bool watcher_stack_usage_disabled() const { return watcher_feature_disabled(watcher_stack_usage_str); }
    bool watcher_dispatch_disabled() const { return watcher_feature_disabled(watcher_dispatch_str); }
    bool watcher_eth_disabled() const { return watcher_feature_disabled(watcher_eth_str); }
    bool watcher_eth_link_status_disabled() const { return watcher_feature_disabled(watcher_eth_link_status_str); }
    bool watcher_cb_sanitize_disabled() const { return watcher_feature_disabled(watcher_cb_sanitize_str); }

    bool watcher_noc_sanitize_disabled() const { return watcher_feature_disabled(watcher_noc_sanitize_str); }

    void disable_watcher_assert() { watcher_disabled_features.insert(watcher_assert_str); }
    void enable_watcher_assert() { watcher_disabled_features.erase(watcher_assert_str); }

    bool get_lightweight_kernel_asserts() const { return lightweight_kernel_asserts; }
    void set_lightweight_kernel_asserts(bool enabled) { lightweight_kernel_asserts = enabled; }

    bool get_llk_asserts() const { return enable_llk_asserts; }
    void set_llk_asserts(bool enabled) { enable_llk_asserts = enabled; }

    bool get_disable_sfploadmacro() const { return disable_sfploadmacro; }

    bool get_allocator_mode_hybrid() const { return allocator_mode_hybrid; }
    void set_allocator_mode_hybrid(bool enable) { allocator_mode_hybrid = enable; }

    bool get_socket_coowners_mirror() const { return socket_coowners_mirror; }

    // TT_METAL_EXECUTOR_THREADS: the host executor pool size (unset: the CPUs in the affinity mask), process-wide.
    static size_t get_executor_threads();
    static bool get_trace_allocation_tracking_enabled();
    static bool get_trace_allocation_diagnostics_enabled();
    static bool get_trace_allocation_skip_program_cache_enabled();

    bool get_shm_tracking_disabled() const { return shm_tracking_disabled; }
    bool get_shm_verbose() const { return shm_verbose; }

    // Info from inspector environment variables, setters included so that user
    // can override with a SW call.
    const std::filesystem::path& get_inspector_log_path() const { return inspector_settings.log_path; }
    bool get_inspector_enabled() const { return inspector_settings.enabled; }
    void set_inspector_enabled(bool enabled) { inspector_settings.enabled = enabled; }
    bool get_inspector_initialization_is_important() const { return inspector_settings.initialization_is_important; }
    void set_inspector_initialization_is_important(bool important) {
        inspector_settings.initialization_is_important = important;
    }
    bool get_inspector_warn_on_write_exceptions() const { return inspector_settings.warn_on_write_exceptions; }
    void set_inspector_warn_on_write_exceptions(bool warn) { inspector_settings.warn_on_write_exceptions = warn; }
    void set_inspector_rpc_server_enabled(bool enabled) { inspector_settings.rpc_server_enabled = enabled; }
    bool get_inspector_capture_tensor_specs() const { return inspector_settings.capture_tensor_specs; }
    void set_inspector_capture_tensor_specs(bool enabled) { inspector_settings.capture_tensor_specs = enabled; }
    bool get_inspector_log_runtime_entries() const { return inspector_settings.log_runtime_entries; }
    void set_inspector_log_runtime_entries(bool enabled) { inspector_settings.log_runtime_entries = enabled; }
    bool get_inspector_log_mesh_buffers() const { return inspector_settings.log_mesh_buffers; }
    void set_inspector_log_mesh_buffers(bool enabled) { inspector_settings.log_mesh_buffers = enabled; }
    bool get_inspector_log_mesh_sockets() const { return inspector_settings.log_mesh_sockets; }
    void set_inspector_log_mesh_sockets(bool enabled) { inspector_settings.log_mesh_sockets = enabled; }
    // Info from DPrint environment variables, setters included so that user can
    // override with a SW call.
    bool get_feature_enabled(RunTimeDebugFeatures feature) const { return feature_targets[feature].enabled; }
    void set_feature_enabled(RunTimeDebugFeatures feature, bool enabled) { feature_targets[feature].enabled = enabled; }
    // Note: dprint cores are logical
    const std::map<CoreType, std::vector<tt::tt_metal::CoreCoord>>& get_feature_cores(
        RunTimeDebugFeatures feature) const {
        return feature_targets[feature].cores;
    }
    void set_feature_cores(
        RunTimeDebugFeatures feature, std::map<CoreType, std::vector<tt::tt_metal::CoreCoord>> cores) {
        feature_targets[feature].cores = std::move(cores);
    }
    // An alternative to setting cores by range, a flag to enable all.
    void set_feature_all_cores(RunTimeDebugFeatures feature, CoreType core_type, int all_cores) {
        feature_targets[feature].all_cores[core_type] = all_cores;
    }
    int get_feature_all_cores(RunTimeDebugFeatures feature, CoreType core_type) const {
        return feature_targets[feature].all_cores.at(core_type);
    }
    // Note: core range is inclusive
    void set_feature_core_range(
        RunTimeDebugFeatures feature, tt::tt_metal::CoreCoord start, tt::tt_metal::CoreCoord end, CoreType core_type) {
        feature_targets[feature].cores[core_type] = std::vector<tt::tt_metal::CoreCoord>();
        for (uint32_t x = start.x; x <= end.x; x++) {
            for (uint32_t y = start.y; y <= end.y; y++) {
                feature_targets[feature].cores[core_type].push_back({x, y});
            }
        }
    }
    const std::vector<int>& get_feature_chip_ids(RunTimeDebugFeatures feature) const {
        return feature_targets[feature].chip_ids;
    }
    void set_feature_chip_ids(RunTimeDebugFeatures feature, std::vector<int> chip_ids) {
        feature_targets[feature].chip_ids = std::move(chip_ids);
    }
    // Directly set mesh coordinates for a feature; resolved to chip IDs by resolve_mesh_coords_to_chip_ids().
    void set_feature_mesh_coords(RunTimeDebugFeatures feature, std::vector<std::pair<uint32_t, uint32_t>> coords) {
        feature_targets[feature].mesh_coords = std::move(coords);
    }
    // An alternative to setting cores by range, a flag to enable all.
    void set_feature_all_chips(RunTimeDebugFeatures feature, bool all_chips) {
        feature_targets[feature].all_chips = all_chips;
    }
    bool get_feature_all_chips(RunTimeDebugFeatures feature) const { return feature_targets[feature].all_chips; }
    const tt_metal::HalProcessorSet& get_feature_processors(RunTimeDebugFeatures feature) const {
        return feature_targets[feature].processors;
    }
    void set_feature_processors(RunTimeDebugFeatures feature, tt_metal::HalProcessorSet processors) {
        feature_targets[feature].processors = processors;
    }
    std::string get_feature_file_name(RunTimeDebugFeatures feature) const { return feature_targets[feature].file_name; }
    void set_feature_file_name(RunTimeDebugFeatures feature, const std::string& file_name) {
        feature_targets[feature].file_name = file_name;
    }
    bool get_feature_one_file_per_risc(RunTimeDebugFeatures feature) const {
        return feature_targets[feature].one_file_per_risc;
    }
    void set_feature_one_file_per_risc(RunTimeDebugFeatures feature, bool one_file_per_risc) {
        feature_targets[feature].one_file_per_risc = one_file_per_risc;
    }
    bool get_feature_prepend_device_core_risc(RunTimeDebugFeatures feature) const {
        return feature_targets[feature].prepend_device_core_risc;
    }
    void set_feature_prepend_device_core_risc(RunTimeDebugFeatures feature, bool prepend_device_core_risc) {
        feature_targets[feature].prepend_device_core_risc = prepend_device_core_risc;
    }
    bool get_feature_tag_firmware(RunTimeDebugFeatures feature) const { return feature_targets[feature].tag_firmware; }
    void set_feature_tag_firmware(RunTimeDebugFeatures feature, bool tag_firmware) {
        feature_targets[feature].tag_firmware = tag_firmware;
    }
    TargetSelection get_feature_targets(RunTimeDebugFeatures feature) const { return feature_targets[feature]; }
    void set_feature_targets(RunTimeDebugFeatures feature, const TargetSelection& targets) {
        feature_targets[feature] = targets;
    }

    bool get_record_noc_transfers() const { return record_noc_transfer_data; }
    void set_record_noc_transfers(bool val) { record_noc_transfer_data = val; }

    bool get_validate_kernel_binaries() const { return validate_kernel_binaries; }
    void set_validate_kernel_binaries(bool val) { validate_kernel_binaries = val; }

    // Returns the string representation for hash computation.
    std::string get_feature_hash_string(RunTimeDebugFeatures feature) const {
        switch (feature) {
            case RunTimeDebugFeatureDprint: return std::to_string(get_feature_enabled(feature));
            case RunTimeDebugFeatureReadDebugDelay:
            case RunTimeDebugFeatureWriteDebugDelay:
            case RunTimeDebugFeatureAtomicDebugDelay:
                if (get_feature_enabled(feature)) {
                    return std::to_string(get_watcher_debug_delay());
                } else {
                    return "false";
                }
            case RunTimeDebugFeatureEnableL1DataCache: return std::to_string(get_feature_enabled(feature));
            default: return "";
        }
    }
    std::string get_compile_hash_string() const {
        std::string compile_hash_str = fmt::format(
            "{}_{}_{}_{}_{}_{}_{}_{}_{}",
            get_watcher_hash(),
            get_sanitizer_hash(),
            get_kernels_early_return(),
            get_measure_dfb_init_time_enabled(),
            get_erisc_iram_enabled(),
            get_enable_2_erisc_mode(),
            get_disable_fabric_2_erisc_mode(),
            get_eth_ptp_trace(),
            get_simulator_enabled());
        for (int i = 0; i < RunTimeDebugFeatureCount; i++) {
            compile_hash_str += "_";
            compile_hash_str += get_feature_hash_string((llrt::RunTimeDebugFeatures)i);
        }
        if (get_brisc_firmware_variant() == BriscFirmwareVariant::Blaze) {
            compile_hash_str += "_blaze_runtime_reload_";
            compile_hash_str += get_brisc_firmware_header();
        }
        // Each ATT map gets its own JIT build directory so toggling ATT does not rebuild the non-ATT
        // tree. Appended only when a map is selected so non-ATT cache keys stay unchanged.
        if (!noc_att_map_.empty()) {
            compile_hash_str += "_att:";
            compile_hash_str += noc_att_map_;
        }
        // The selects are compile-time constants, so runs with different selects need separate builds.
        if (profiler_riscv_pmc_enabled) {
            compile_hash_str += fmt::format("_pmc{:x}_{:x}", profiler_riscv_pmc_event3, profiler_riscv_pmc_event4);
        }
        // The NoC counter group mask is a compile-time constant of the firmware; appended only when the feature is on.
        if (profiler_noc_counters_groups != 0) {
            compile_hash_str += fmt::format("_noc{:x}", profiler_noc_counters_groups);
        }
        // Likewise the router counter option mask.
        if (profiler_router_counters_mask != 0) {
            compile_hash_str += fmt::format("_rtr{:x}", profiler_router_counters_mask);
        }
        return compile_hash_str;
    }

    // The data-movement selects only exist on Quasar, so only its build key takes them.
    std::string get_riscv_pmc_dm_hash_string() const {
        std::string hash;
        if (profiler_riscv_pmc_enabled) {
            if (profiler_riscv_pmc_dm_event3 != 0 || profiler_riscv_pmc_dm_event4 != 0) {
                hash += fmt::format("_dm{:x}_{:x}", profiler_riscv_pmc_dm_event3, profiler_riscv_pmc_dm_event4);
            }
            if (profiler_riscv_pmc_dm_event5 != 0 || profiler_riscv_pmc_dm_event6 != 0) {
                hash += fmt::format("_dmu{:x}_{:x}", profiler_riscv_pmc_dm_event5, profiler_riscv_pmc_dm_event6);
            }
        }
        return hash;
    }

    // Used for both watcher and dprint servers, this dev option (no corresponding env var) sets
    // whether to catch exceptions (test mode = true) coming from debug servers or to throw them
    // (test mode = false). We need to catch for gtesting, since an unhandled exception will kill
    // the gtest (and can't catch an exception from the server thread in main thread), but by
    // default we should throw so that the user can see the exception as soon as it happens.
    bool get_test_mode_enabled() const { return test_mode_enabled.load(std::memory_order_relaxed); }
    void set_test_mode_enabled(bool enable) { test_mode_enabled.store(enable, std::memory_order_relaxed); }

    bool get_profiler_enabled() const { return profiler_enabled; }
    bool get_profiler_do_dispatch_cores() const { return profile_dispatch_cores; }
    bool get_profiler_do_idle_eth_cores() const { return profile_idle_eth_cores; }
    bool get_profiler_sync_enabled() const { return profiler_sync_enabled; }
    bool get_profiler_trace_only() const { return profiler_trace_profiler; }
    bool get_profiler_trace_tracking() const { return profiler_trace_tracking; }
    bool get_profiler_mid_run_dump() const { return profiler_mid_run_dump; }
    bool get_profiler_cpp_post_process() const { return profiler_cpp_post_process; }
    bool get_profiler_sum() const { return profiler_sum; }
    bool get_profiler_accumulate() const { return profiler_accumulate; }
    std::optional<uint32_t> get_profiler_program_support_count() const { return profiler_program_support_count; }
    void set_profiler_program_support_count(uint32_t profiler_program_support_count) {
        this->profiler_program_support_count = profiler_program_support_count;
    }
    bool get_profiler_buffer_usage_enabled() const { return profiler_buffer_usage_enabled; }
    bool get_profiler_noc_events_enabled() const { return profiler_noc_events_enabled; }
    bool get_streaming_profiler_sync_events_enabled() const { return streaming_profiler_sync_events_enabled; }
    bool get_streaming_profiler_sync_check_enabled() const { return streaming_profiler_sync_check_enabled; }
    bool get_streaming_profiler_inline_enabled() const { return streaming_profiler_inline_enabled; }
    bool get_streaming_profiler_enabled() const { return streaming_profiler_enabled; }
    uint32_t get_profiler_perf_counter_mode() const { return profiler_perf_counter_mode; }
    bool get_profiler_dram_counters_enabled() const { return profiler_dram_counters_enabled; }
    bool get_profiler_dram_counters_calibrate() const { return profiler_dram_counters_calibrate; }
    bool get_profiler_eth_counters_enabled() const { return profiler_eth_counters_enabled; }
    bool get_profiler_eth_counters_calibrate() const { return profiler_eth_counters_calibrate; }
    bool get_profiler_riscv_pmc_enabled() const { return profiler_riscv_pmc_enabled; }
    uint32_t get_profiler_riscv_pmc_event3() const { return profiler_riscv_pmc_event3; }
    uint32_t get_profiler_riscv_pmc_event4() const { return profiler_riscv_pmc_event4; }
    uint32_t get_profiler_riscv_pmc_dm_event3() const { return profiler_riscv_pmc_dm_event3; }
    uint32_t get_profiler_riscv_pmc_dm_event4() const { return profiler_riscv_pmc_dm_event4; }
    uint32_t get_profiler_riscv_pmc_dm_event5() const { return profiler_riscv_pmc_dm_event5; }
    uint32_t get_profiler_riscv_pmc_dm_event6() const { return profiler_riscv_pmc_dm_event6; }
    uint32_t get_profiler_noc_counters_groups() const { return profiler_noc_counters_groups; }
    bool get_profiler_noc_counters_enabled() const { return profiler_noc_counters_groups != 0; }
    uint32_t get_profiler_router_counters_mask() const { return profiler_router_counters_mask; }
    bool get_profiler_router_counters_enabled() const { return profiler_router_counters_mask != 0; }
    std::string get_profiler_noc_events_report_path() const { return profiler_noc_events_report_path; }
    bool get_profiler_disable_dump_to_files() const { return profiler_disable_dump_to_files; }
    bool get_profiler_disable_push_to_tracy() const { return profiler_disable_push_to_tracy; }
    bool get_streaming_profiler_tracy_enabled() const { return streaming_profiler_tracy_enabled; }
    uint32_t get_streaming_profiler_spool_mb() const { return streaming_profiler_spool_mb; }
    uint32_t get_streaming_profiler_fifo_mb() const { return streaming_profiler_fifo_mb; }
    const std::string& get_streaming_profiler_ops_csv_path() const { return streaming_profiler_ops_csv_path; }
    const std::string& get_streaming_profiler_zone_csv_path() const { return streaming_profiler_zone_csv_path; }
    void set_experimental_noc_debug_dump_enabled(bool enabled);
    bool get_experimental_noc_debug_dump_enabled() const { return experimental_noc_debug_dump_enabled; }
    // How often the NOC-debug-dump background thread polls for stalled cores (light, unblocking poll).
    std::chrono::milliseconds get_noc_debug_poll_interval() const { return noc_debug_poll_interval; }
    void set_noc_debug_poll_interval(std::chrono::milliseconds interval) { noc_debug_poll_interval = interval; }
    // How often the thread self-triggers a full read + process + report + discharge. Rounded up to a whole number
    // of poll intervals. Zero disables the self-triggered full read entirely (events are then only processed on a
    // user read or at device close).
    std::chrono::milliseconds get_noc_debug_full_read_interval() const { return noc_debug_full_read_interval; }
    void set_noc_debug_full_read_interval(std::chrono::milliseconds interval) {
        noc_debug_full_read_interval = interval;
    }
    // Bounded-lateness margin held back when processing events mid-run. MUST exceed the poll interval above, which
    // is what bounds how long a stalled core can stay unrecorded; otherwise a cross-core violation can be judged
    // before the peer core's earlier event has arrived. Validated in start_debug_dump_thread().
    std::chrono::milliseconds get_noc_debug_watermark_margin() const { return noc_debug_watermark_margin; }
    void set_noc_debug_watermark_margin(std::chrono::milliseconds margin) { noc_debug_watermark_margin = margin; }

    void set_checkpoint_enabled(bool v) { checkpoint_enabled = v; }
    bool get_checkpoint_enabled() const { return checkpoint_enabled; }

    void set_kernels_nullified(bool v) { null_kernels = v; }
    bool get_kernels_nullified() const { return null_kernels; }

    void set_kernels_early_return(bool v) { kernels_early_return = v; }
    bool get_kernels_early_return() const { return kernels_early_return; }

    bool get_measure_dfb_init_time_enabled() const { return measure_dfb_init_time_enabled; }

    bool get_clear_l1() const { return clear_l1; }
    void set_clear_l1(bool clear) { clear_l1 = clear; }

    bool get_clear_dram() const { return clear_dram; }
    void set_clear_dram(bool clear) { clear_dram = clear; }

    size_t get_pinned_memory_cache_limit_bytes() const { return pinned_memory_cache_limit_bytes; }
    void set_pinned_memory_cache_limit_bytes(size_t limit_bytes) { pinned_memory_cache_limit_bytes = limit_bytes; }

    std::optional<uint32_t> get_tdp_limit_watts() const { return tdp_limit_watts; }
    void set_tdp_limit_watts(std::optional<uint32_t> limit_watts) { tdp_limit_watts = limit_watts; }

    std::string get_visible_devices() const { return visible_devices; }
    std::string get_arch_name() const { return arch_name; }
    bool get_tracy_mid_run_push() const { return tracy_mid_run_push; }

    bool get_skip_loading_fw() const { return skip_loading_fw; }

    bool get_jit_analytics_enabled() const { return jit_analytics_enabled; }
    void set_jit_analytics_enabled(bool enable) { jit_analytics_enabled = enable; }

    // Whether to compile with -g to include DWARF debug info in the binary. TT_METAL_RISCV_DEBUG_INFO=0/1 decides
    // when set. Unset, it follows the Inspector (tt-triage reads the debug info for hang callstacks), except on a
    // simulator, where nothing reads it unless DPRINT is on (enum names and callstacks) or a debug tool can attach
    // (TT_METAL_SIMULATOR_SERVE_OVER_SOCKETS).
    bool get_riscv_debug_info_enabled() const {
        if (riscv_debug_info_override) {
            return *riscv_debug_info_override;
        }
        if (get_simulator_enabled() && !get_feature_enabled(RunTimeDebugFeatureDprint) &&
            !simulator_serve_over_sockets) {
            return false;
        }
        return get_inspector_enabled();
    }
    void set_riscv_debug_info_enabled(bool enable) { riscv_debug_info_override = enable; }

    unsigned get_num_hw_cqs() const { return num_hw_cqs; }
    void set_num_hw_cqs(unsigned num) { num_hw_cqs = num; }

    uint32_t get_watcher_debug_delay() const { return watcher_debug_delay; }
    void set_watcher_debug_delay(uint32_t delay) { watcher_debug_delay = delay; }

    bool get_dispatch_data_collection_enabled() const { return enable_dispatch_data_collection; }
    void set_dispatch_data_collection_enabled(bool enable) { enable_dispatch_data_collection = enable; }

    bool get_host_transfer_stats_enabled() const { return enable_host_transfer_stats; }
    void set_host_transfer_stats_enabled(bool enable) { enable_host_transfer_stats = enable; }

    bool get_generate_fabric_manifest() const { return generate_fabric_manifest; }
    void set_generate_fabric_manifest(bool enable) { generate_fabric_manifest = enable; }

    bool get_hw_cache_invalidation_enabled() const { return this->enable_hw_cache_invalidation; }

    bool get_relaxed_memory_ordering_disabled() const { return this->disable_relaxed_memory_ordering; }
    // Callers also check for Blackhole; the option is arch-agnostic.
    bool get_l1_ecc_halt_enabled() const { return !this->disable_l1_ecc_halt; }
    bool get_gathering_enabled() const { return this->enable_gathering; }

    std::optional<tt_metal::DispatchCoreType> get_dispatch_core_type_override() const {
        return dispatch_core_type_override;
    }

    bool get_simulator_enabled() const { return runtime_target_device_ == TargetDevice::Simulator; }
    bool is_simulator_or_emulated() const {
        return runtime_target_device_ == TargetDevice::Simulator || runtime_target_device_ == TargetDevice::Emule;
    }
    const std::filesystem::path& get_simulator_path() const { return simulator_path; }
    // The simulator directory name: the last component of TT_METAL_SIMULATOR, trailing '/' ignored.
    // Empty unless the simulator target is selected.
    std::string get_simulator_name() const {
        if (!get_simulator_enabled()) {
            return {};
        }
        std::string simulator = simulator_path.string();
        while (simulator.size() > 1 && simulator.back() == '/') {
            simulator.pop_back();
        }
        return std::filesystem::path(simulator).filename().string();
    }
    bool is_qsr_s1_simulator() const { return get_simulator_name().starts_with("emu-qsr-s1"); }
    // UMD picks ttsim over RTL emulation by the .so extension. A simulation server's client (a directory) learns
    // the host's backend from the served devices once the cluster connects.
    bool is_ttsim_simulator() const {
        return get_simulator_enabled() && (simulator_path.extension() == ".so" || simulation_backend_is_ttsim);
    }
    void set_simulation_backend_is_ttsim(bool ttsim) { simulation_backend_is_ttsim = ttsim; }
    const std::string& get_emu_server() const { return emu_server; }
    // TT_METAL_EMU_SOC_DESC: one SoC descriptor for the emulated package, or a comma-separated list that gives logical
    // chip i the i-th, so a test cluster descriptor can present the package as several chips. The Mock target uses the
    // list too, when set, so host-only runs see the same chips.
    const std::vector<std::string>& get_emu_soc_desc_paths() const { return emu_soc_desc_paths; }
    // TT_METAL_EMU_CLUSTER_DESC: test cluster descriptor for the EmuAxi target, or empty for the single chip 0.
    // Set only together with TT_METAL_EMU_SERVER.
    const std::string& get_emu_cluster_desc_path() const { return emu_cluster_desc_path; }
    const std::string& get_grendel_jtag_server() const { return grendel_jtag_server; }
    const std::string& get_grendel_jtag_soc_desc_path() const { return grendel_jtag_soc_desc_path; }
    const std::string& get_grendel_jtag_transport() const { return grendel_jtag_transport; }
    uint32_t get_grendel_jtag_chiplet() const { return grendel_jtag_chiplet; }

    bool get_erisc_iram_enabled() const {
        // Disabled when debug tools are enabled due to IRAM size
        return !get_watcher_enabled() && !get_feature_enabled(RunTimeDebugFeatureDprint) && !profiler_enabled;
    }
    bool get_fast_dispatch() const { return fast_dispatch; }

    void set_fast_dispatch(bool enable) { fast_dispatch = enable; }

    // If this fallback is removed, should also remove dispatch_cores entry from core descriptor YAML files.
    bool get_use_quasar_tensix_dispatch_cores() const { return use_quasar_tensix_dispatch_cores; }

    // Quasar: whether dispatch engines must signal workers over the NOC rather than through FDS (TT_METAL_DISABLE_FDS).
    bool get_disable_fds() const { return disable_fds; }

    // Quasar ATT map selected for device NoC traffic (TT_METAL_NOC_ATT); nullopt = plain XY addressing.
    std::optional<std::string_view> get_noc_att_map() const {
        if (noc_att_map_.empty()) {
            return std::nullopt;
        }
        return std::string_view(noc_att_map_);
    }
    // True when TT_METAL_NOC_ATT was set explicitly.
    bool is_noc_att_specified() const { return noc_att_specified_; }
    void set_noc_att_map(std::string map) { noc_att_map_ = std::move(map); }

    bool get_skip_eth_cores_with_retrain() const { return skip_eth_cores_with_retrain; }

    uint32_t get_arc_debug_buffer_size() const { return arc_debug_buffer_size; }
    void set_arc_debug_buffer_size(uint32_t size) { arc_debug_buffer_size = size; }

    bool get_disable_dma_ops() const { return disable_dma_ops.load(std::memory_order_relaxed); }

    bool get_force_context_reinit() const { return force_context_reinit; }

    // Presence-based override to force-disable fabric 2-ERISC
    bool get_disable_fabric_2_erisc_mode() const { return disable_fabric_2_erisc_mode; }

    // Inter-mesh fabric traffic on VC0, with no VC1
    bool get_disable_fabric_intermesh_vc() const { return disable_fabric_intermesh_vc; }

    // Feature flag to enable 2-erisc mode on Blackhole
    bool get_enable_2_erisc_mode() const { return enable_2_erisc_mode; }

    void set_enable_2_erisc_mode(bool enable) { enable_2_erisc_mode = enable; }

    bool get_eth_ptp_trace() const { return eth_ptp_trace; }

    void set_eth_ptp_trace(bool enable) { eth_ptp_trace = enable; }

    std::optional<bool> get_blackhole_dram_programmable_cores_override() const {
        return blackhole_dram_programmable_cores_override;
    }

    const std::vector<std::pair<uint32_t, uint32_t>>& get_dram_kernel_seats() const { return dram_kernel_seats; }

    bool is_custom_fabric_mesh_graph_desc_path_specified() const { return is_custom_fabric_mesh_graph_desc_path_set; }
    std::string get_custom_fabric_mesh_graph_desc_path() const { return custom_fabric_mesh_graph_desc_path; }

    // TT_MESH_ID / TT_MESH_HOST_RANK. Mesh 0 / MESH_HOST_RANK_UNSET (resolved by the topology mapper) unless the
    // launcher assigned this process a binding.
    tt::tt_fabric::MeshId get_fabric_mesh_id() const { return fabric_mesh_id; }
    tt::tt_fabric::MeshHostRankId get_fabric_mesh_host_rank() const { return fabric_mesh_host_rank; }

    // Factory System Descriptor (FSD) path. Empty when unset.
    bool has_factory_system_descriptor_path() const { return !factory_system_descriptor_path.empty(); }
    const std::string& get_factory_system_descriptor_path() const { return factory_system_descriptor_path; }
    void set_factory_system_descriptor_path(const std::string& path) { factory_system_descriptor_path = path; }

    bool get_log_kernels_compilation_commands() const { return log_kernels_compilation_commands; }

    // If true, the fabric (routers) will collect coarse grain telemetry data in software. This flag's state does not
    // affect the ability to capture Ethernet Subsystem register-read-based telemetry data.
    // This BW telemetry is coarse grain and records the total time that the reouter has unsent and inflight packets.
    //
    // NOTE: Enabling this option will lead to a 0-2% performance degradation for fabric traffic.
    bool get_enable_fabric_bw_telemetry() const { return enable_fabric_bw_telemetry; }

    bool get_topology_mapping_use_sat_engine() const { return topology_mapping_use_sat_engine_; }
    void set_enable_fabric_bw_telemetry(bool enable) { enable_fabric_bw_telemetry = enable; }

    bool get_enable_fabric_telemetry() const { return enable_fabric_telemetry; }
    void set_enable_fabric_telemetry(bool enable) { enable_fabric_telemetry = enable; }
    void set_enable_all_telemetry() {
        enable_fabric_telemetry = true;
        fabric_telemetry_settings.stats_mask = FabricTelemetrySettings::kAllStatsMask;
        fabric_telemetry_settings.enabled = true;
    }
    const FabricTelemetrySettings& get_fabric_telemetry_settings() const { return fabric_telemetry_settings; }

    // If true, enables code profiling for receiver channel forward operations
    bool get_enable_fabric_code_profiling_rx_ch_fwd() const { return fabric_profiling_settings.enable_rx_ch_fwd; }
    void set_enable_fabric_code_profiling_rx_ch_fwd(bool enable) {
        fabric_profiling_settings.enable_rx_ch_fwd = enable;
    }

    // If true, enables channel trimming resource usage capture on fabric routers
    bool get_enable_channel_trimming_capture() const { return enable_channel_trimming_capture; }
    void set_enable_channel_trimming_capture(bool enable) { enable_channel_trimming_capture = enable; }

    // If true, fabric routers store each channel's progress (slot pointers and counts) into a block in their leftover
    // L1, for the fabric debug visualizer to read
    bool get_enable_fabric_channel_progress_log() const { return enable_fabric_channel_progress_log; }
    void set_enable_fabric_channel_progress_log(bool enable) { enable_fabric_channel_progress_log = enable; }

    // Channel trimming profile import path
    bool has_fabric_trimming_profile() const { return !fabric_trimming_profile_path.empty(); }
    const std::string& get_fabric_trimming_profile_path() const { return fabric_trimming_profile_path; }
    void set_fabric_trimming_profile_path(const std::string& path) { fabric_trimming_profile_path = path; }

    // Channel trimming global override path
    bool has_fabric_trimming_override() const { return !fabric_trimming_override_path.empty(); }
    const std::string& get_fabric_trimming_override_path() const { return fabric_trimming_override_path; }
    void set_fabric_trimming_override_path(const std::string& path) { fabric_trimming_override_path = path; }

    // Fabric VC2 enable
    bool get_enable_fabric_vc2() const { return enable_fabric_vc2; }
    bool get_fabric_eth_fec_decoder_bypass() const { return fabric_eth_fec_decoder_bypass; }
    void set_fabric_eth_fec_decoder_bypass(bool enable) { fabric_eth_fec_decoder_bypass = enable; }
    void set_enable_fabric_vc2(bool enable) { enable_fabric_vc2 = enable; }

    // Fabric host_rdma sender channel enable
    bool get_enable_fabric_host_rdma() const { return enable_fabric_host_rdma; }
    void set_enable_fabric_host_rdma(bool enable) { enable_fabric_host_rdma = enable; }

    // EXPERIMENTAL: Fabric VC1 inter-mesh pass-through enable (A->B->C). Not deadlock-safe.
    bool get_enable_fabric_mesh_pass_through() const { return enable_fabric_mesh_pass_through; }
    void set_enable_fabric_mesh_pass_through(bool enable) { enable_fabric_mesh_pass_through = enable; }

    // EXPERIMENTAL: graph-based fabric builder
    bool get_fabric_graph_builder() const { return fabric_graph_builder; }
    void set_fabric_graph_builder(bool enable) { fabric_graph_builder = enable; }

    bool get_fabric_inter_domain() const { return fabric_inter_domain; }
    void set_fabric_inter_domain(bool enable) { fabric_inter_domain = enable; }
    const std::set<uint32_t>& get_fabric_inter_domain_down_planes() const { return fabric_inter_domain_down_planes; }
    void set_fabric_inter_domain_down_planes(std::set<uint32_t> planes) {
        fabric_inter_domain_down_planes = std::move(planes);
    }

    // Reliability mode override accessor
    std::optional<tt::tt_fabric::FabricReliabilityMode> get_reliability_mode() const { return reliability_mode; }

    // Cluster id to stamp on the discovered cluster descriptor. Nullopt on bare metal, where UMD
    // falls back to the OS hostname; set from TT_METAL_CLUSTER_ID in a container or a VM, where the
    // hostname names the container or the guest rather than the accelerator group.
    const std::optional<std::string>& get_cluster_id() const { return cluster_id; }

    // Mock cluster accessors
    // A mock cluster has no device behind it. An emulated device takes its cluster shape from the same
    // descriptor but runs kernels, so it is not mock.
    bool get_mock_enabled() const { return has_mock_cluster_desc() && runtime_target_device_ != TargetDevice::Emule; }
    bool has_mock_cluster_desc() const { return !mock_cluster_desc_path.empty(); }
    // TT_METAL_MOCK_CLUSTER_DESC_PATH, or the programmatic mock descriptor; empty when unset. The Mock and Emule
    // targets require it, and the Simulator target uses it when set.
    const std::string& get_mock_cluster_desc_path() const { return mock_cluster_desc_path; }
    const std::string& get_emule_soc_desc_path() const { return emule_soc_desc_path; }
    // Set mock cluster descriptor from a filename.
    // Searches the tt-cluster-descriptors submodule first (these take precedence when
    // the same filename exists in both locations), then falls back to the UMD
    // cluster_descriptor_examples directory.
    // The descriptors submodule is organized into architecture subdirectories
    // (wormhole/, blackhole/, superclusters/...), so a bare filename is resolved by
    // recursively searching the submodule tree.
    // NOTE: Must be called before Cluster is created (e.g., in MetalContext constructor).
    void set_mock_cluster_desc(const std::string& filename) {
        if (filename.empty()) {
            return;
        }
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path root = get_root_dir();
        const fs::path custom_root = root / "tt_metal/third_party/tt-cluster-descriptors";

        // Try the path as given (relative to the submodule root), then fall back to a
        // recursive search by filename across the arch subdirectories.
        fs::path resolved = custom_root / filename;
        if (!(fs::exists(resolved, ec) && !ec)) {
            resolved.clear();
            const fs::path wanted = fs::path(filename).filename();
            if (fs::exists(custom_root, ec) && !ec) {
                for (auto it = fs::recursive_directory_iterator(custom_root, ec);
                     !ec && it != fs::recursive_directory_iterator();
                     it.increment(ec)) {
                    if (!it->is_directory(ec) && it->path().filename() == wanted) {
                        resolved = it->path();
                        break;
                    }
                }
            }
        }

        mock_cluster_desc_path =
            !resolved.empty()
                ? resolved.string()
                : (root / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples" / filename).string();
        // Mock mode always overrides the simulator: configure_mock_mode() is an explicit
        // request for a fully mocked environment, so libttsim must not be used even if
        // TT_METAL_SIMULATOR is set in the environment.
        runtime_target_device_ = tt::TargetDevice::Mock;
    }
    void clear_mock_cluster_desc() {
        mock_cluster_desc_path.clear();
        // Restore to Simulator if TT_METAL_SIMULATOR was set, otherwise Silicon.
        runtime_target_device_ = simulator_path.empty() ? tt::TargetDevice::Silicon : tt::TargetDevice::Simulator;
    }

    // Target device accessor
    TargetDevice get_target_device() const { return runtime_target_device_; }

    std::chrono::duration<float> get_timeout_duration_for_operations() const {
        return std::chrono::duration<float>(timeout_duration_for_operations.load(std::memory_order_relaxed));
    }
    void set_timeout_duration_for_operations(std::chrono::duration<float> timeout) {
        timeout_duration_for_operations.store(timeout.count(), std::memory_order_relaxed);
    }
    std::string get_dispatch_timeout_command_to_execute() const { return dispatch_timeout_command_to_execute; }
    uint32_t get_dispatch_progress_update_ms() const { return dispatch_progress_update_ms; }

    bool get_dispatch_telemetry_disabled() const { return dispatch_telemetry_disabled; }
    bool get_workload_fan_out() const { return workload_fan_out; }

    // Mesh graph descriptor version accessor
    bool get_use_mesh_graph_descriptor_2_0() const { return use_mesh_graph_descriptor_2_0; }

    bool get_force_jit_compile() const { return force_jit_compile; }
    void set_force_jit_compile(bool enable) { force_jit_compile = enable; }

    bool get_numa_based_affinity() const { return numa_based_affinity; }

    bool is_dram_backed_cq_specified() const { return dram_backed_cq_env_var_set; }
    bool get_dram_backed_cq() const { return dram_backed_cq; }
    void set_dram_backed_cq(bool enable) { dram_backed_cq = enable; }

    bool get_simulator_direct_tensor_writes() const { return simulator_direct_tensor_writes; }

    bool get_simulator_serve_over_sockets() const { return simulator_serve_over_sockets; }
    void set_simulator_serve_over_sockets(bool enable) { simulator_serve_over_sockets = enable; }

    bool get_simulator_dram_uncapped() const { return simulator_dram_uncapped; }

    uint32_t get_quasar_noc_api_version() const { return quasar_noc_api_version; }

    std::optional<uint32_t> get_fabric_pre_router_sync_barrier_timeout_ms() const {
        return fabric_pre_router_sync_barrier_timeout_ms;
    }

    std::optional<tt_metal::KernelBuildOptLevel> get_fabric_kernel_opt_level() const { return fabric_kernel_opt_level; }
    void set_fabric_kernel_opt_level(std::optional<tt_metal::KernelBuildOptLevel> opt_level) {
        fabric_kernel_opt_level = opt_level;
    }

    bool get_dump_build_commands() const { return dump_build_commands; }

    bool get_disable_precompiled_fw() const { return disable_precompiled_fw; }
    void set_disable_precompiled_fw(bool disable) { disable_precompiled_fw = disable; }
    BriscFirmwareVariant get_brisc_firmware_variant() const { return brisc_firmware_variant; }
    const std::string& get_brisc_firmware_header() const { return brisc_firmware_header; }

    uint32_t get_device_print_dispatch_stall_us() const { return device_print_dispatch_stall_us; }
    void set_device_print_dispatch_stall_us(uint32_t v) { device_print_dispatch_stall_us = v; }

    uint32_t get_device_print_dispatch_full_us() const { return device_print_dispatch_full_us; }
    void set_device_print_dispatch_full_us(uint32_t v) { device_print_dispatch_full_us = v; }

    uint32_t get_device_print_dispatch_l1_cache_bytes() const { return device_print_dispatch_l1_cache_bytes; }
    void set_device_print_dispatch_l1_cache_bytes(uint32_t v) { device_print_dispatch_l1_cache_bytes = v; }

    const SanitizerSettings& get_sanitizer_settings() const { return sanitizer_settings; }

    // Parse all feature-specific environment variables, after hal is initialized.
    // (Needed because syntax of some env vars is arch-dependent.)
    void ParseAllFeatureEnv(const tt_metal::Hal& hal);

    // Resolve FabricNodeIds to physical chip IDs using the control plane.
    // This must be called after the control plane is initialized, since during
    // rtoptions parsing we don't have access to the control plane yet.
    void resolve_fabric_node_ids_to_chip_ids(const tt::tt_fabric::ControlPlane& control_plane);

    // Resolve mesh coordinates (row, col) in the global system mesh to physical chip IDs.
    // This must be called after the system mesh is initialized (which in turn requires the
    // control plane). Coordinates that belong to remote hosts in a multi-host system are
    // skipped with a warning.
    void resolve_mesh_coords_to_chip_ids(const tt::tt_metal::distributed::SystemMesh& system_mesh);

private:
    // Helper functions to parse feature-specific environment variables.
    void ParseFeatureEnv(RunTimeDebugFeatures feature, const tt_metal::Hal& hal);
    void ParseFeatureCoreRange(RunTimeDebugFeatures feature, const std::string& env_var, CoreType core_type);
    bool ParseFeatureChipIds(
        RunTimeDebugFeatures feature, const std::string& env_var);  // Returns true if chips are specified
    bool ParseFeatureNodeIds(
        RunTimeDebugFeatures feature, const std::string& env_var);  // Returns true if nodes are specified
    void ParseFeatureRiscvMask(RunTimeDebugFeatures feature, const std::string& env_var, const tt_metal::Hal& hal);
    void ParseFeatureFileName(RunTimeDebugFeatures feature, const std::string& env_var);
    void ParseFeatureOneFilePerRisc(RunTimeDebugFeatures feature, const std::string& env_var);
    void ParseFeaturePrependDeviceCoreRisc(RunTimeDebugFeatures feature, const std::string& env_var);
    void ParseFeatureTagFirmware(RunTimeDebugFeatures feature, const std::string& env_var);
    void ParseFabricTelemetryEnv(const char* value);
    void HandleEnvVar(
        EnvVarID id, const char* value);  // Handle single env var (value usually non-null, see cpp for details)
    void InitializeFromEnvVars();         // Initialize all environment variables from table
    // Helper function to parse watcher-specific environment variables.
    void ParseWatcherEnv();
    // Parse (row,col) mesh coordinate tuples from an environment variable.
    // Returns true if the variable was set.
    bool ParseFeatureMeshCoords(RunTimeDebugFeatures feature, const std::string& env_var);

    // Watcher feature name strings (used in env vars + defines in the device code), as well as a
    // set to track disabled features.
    const std::string watcher_waypoint_str = "WAYPOINT";
    const std::string watcher_noc_sanitize_str = "NOC_SANITIZE";
    const std::string watcher_assert_str = "ASSERT";
    const std::string watcher_pause_str = "PAUSE";
    const std::string watcher_ring_buffer_str = "RING_BUFFER";
    const std::string watcher_stack_usage_str = "STACK_USAGE";
    const std::string watcher_dispatch_str = "DISPATCH";
    const std::string watcher_eth_str = "ETH";
    const std::string watcher_eth_link_status_str = "ETH_LINK_STATUS";
    const std::string watcher_sanitize_read_only_l1_str = "SANITIZE_READ_ONLY_L1";
    const std::string watcher_sanitize_write_only_l1_str = "SANITIZE_WRITE_ONLY_L1";
    const std::string watcher_cb_sanitize_str = "CB_SANITIZE";
    std::set<std::string> watcher_disabled_features;
    bool watcher_feature_disabled(const std::string& name) const { return watcher_disabled_features.contains(name); }
};

// Function declarations for operation timeout and synchronization
std::chrono::duration<float> get_timeout_duration_for_operations();

}  // namespace tt::llrt
