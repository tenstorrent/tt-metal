// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <unordered_set>

#include <hostdevcommon/common_values.hpp>
#include <hostdevcommon/dispatch_telemetry_types.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "impl/kernels/kernel_types.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/context_types.hpp"
#include "impl/dispatch/hardware_command_queue.hpp"
#include "llrt/hal/generated/dev_msgs.hpp"
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include "impl/trace/trace_buffer.hpp"
#include <tt_stl/span.hpp>
#include <tt-metalium/utils/program_cache.hpp>

namespace tt::tt_metal {
class CqBacking;
class HostCq;
class SubDeviceManagerTracker;
class AllocatorImpl;
class DispatchTopology;
class SharedMemoryStatsProvider;
namespace detail {
class ProgramImpl;
}

// A physical PCIexpress Tenstorrent device
class Device final {
public:
    Device() = delete;
    Device(
        MetalEnv* env,
        MetalContext* context,
        ChipId device_id,
        uint8_t num_hw_cqs,
        std::size_t l1_small_size,
        std::size_t trace_region_size,
        ttsl::Span<const std::uint32_t> l1_bank_remap = {},
        bool minimal = false,
        uint32_t worker_thread_core = 0,
        uint32_t completion_queue_reader_core = 0,
        std::size_t worker_l1_size = DEFAULT_WORKER_L1_SIZE);

    ~Device();

    // TODO: Add copy/move semantics
    Device(const Device& other) = delete;
    Device& operator=(const Device& other) = delete;

    // Move constructor/assignment deleted due to active_programs_mutex_ (std::mutex is not movable)
    Device(Device&& other) noexcept = delete;
    Device& operator=(Device&& other) noexcept = delete;

    ContextId get_context_id() const { return context_->get_context_id(); }

    tt::ARCH arch() const;

    ChipId id() const { return id_; }
    // For a single device, build id is the same as device id
    ChipId build_id() const { return id_; }

    uint8_t num_hw_cqs() const { return num_hw_cqs_; }

    bool is_initialized() const { return this->initialized_; }

    int num_dram_channels() const;
    uint32_t l1_size_per_core() const;
    uint32_t dram_size_per_channel() const;
    int get_clock_rate_mhz() const;
    CoreCoord grid_size() const;
    CoreCoord logical_grid_size() const;
    CoreCoord dram_grid_size() const;

    // Given a coordinate in Virtual NOC0 Space, get the equivalent coordinate in Virtual noc_index space
    CoreCoord virtual_noc0_coordinate(uint8_t noc_index, CoreCoord coord) const;

    std::vector<CoreCoord> worker_cores_from_logical_cores(const std::vector<CoreCoord>& logical_cores) const;
    std::vector<CoreCoord> ethernet_cores_from_logical_cores(
        const std::vector<CoreCoord>& logical_cores) const;
    std::vector<CoreCoord> get_optimal_dram_bank_to_logical_worker_assignment(NOC noc) const;

    CoreCoord virtual_core_from_logical_core(const CoreCoord& logical_coord, const CoreType& core_type) const;
    CoreCoord worker_core_from_logical_core(const CoreCoord& logical_core) const;
    CoreCoord logical_core_from_worker_core(const CoreCoord& virtual_coord) const;

    // Ethernet API
    CoreCoord ethernet_core_from_logical_core(const CoreCoord& logical_core) const;
    CoreCoord logical_core_from_ethernet_core(const CoreCoord& ethernet_core) const;
    // `skip_reserved_tunnel_cores` is ignored on BH because there are no ethernet cores used for Fast Dispatch
    // tunneling
    std::unordered_set<CoreCoord> get_active_ethernet_cores(bool skip_reserved_tunnel_cores = false) const;
    std::unordered_set<CoreCoord> get_inactive_ethernet_cores() const;
    // `skip_reserved_tunnel_cores` is ignored on BH because there are no ethernet cores used for Fast Dispatch
    // tunneling
    bool is_active_ethernet_core(CoreCoord logical_core, bool skip_reserved_tunnel_cores = false) const;
    std::tuple<ChipId, CoreCoord> get_connected_ethernet_core(CoreCoord eth_core) const;
    std::vector<CoreCoord> get_ethernet_sockets(ChipId connected_chip_id) const;
    bool is_inactive_ethernet_core(CoreCoord logical_core) const;

    CoreCoord compute_with_storage_grid_size() const;

    const std::unique_ptr<Allocator>& allocator() const;
    const std::unique_ptr<Allocator>& allocator(SubDeviceId sub_device_id) const;

    CoreCoord logical_core_from_dram_channel(uint32_t dram_channel) const;
    uint32_t dram_channel_from_logical_core(const CoreCoord& logical_core) const;
    uint32_t dram_channel_from_virtual_core(const CoreCoord& virtual_core) const;

    // Set of logical ethernet core coordinates
    // core.x represents connectivity to one other chip, i.e. cores with <x> all connect to same chip
    // core.y represents different channels along one <x>
    const std::set<CoreCoord>& ethernet_cores() const { return this->ethernet_cores_; }

    uint32_t get_noc_unicast_encoding(uint8_t noc_index, const CoreCoord& core) const;
    uint32_t get_noc_multicast_encoding(uint8_t noc_index, const CoreRange& cores) const;

    HostCq& host_cq(uint8_t cq_id);
    CqBacking& cq_backing();
    HWCommandQueue& command_queue(uint8_t cq_id);

    // Checks that the given arch is on the given pci_slot and that it's responding
    // Puts device into reset
    bool initialize(
        uint8_t num_hw_cqs,
        size_t l1_small_size,
        size_t trace_region_size,
        size_t worker_l1_size,
        ttsl::Span<const std::uint32_t> l1_bank_remap = {},
        bool minimal = false);
    void init_command_queue_host();
    void init_command_queue_device();

    void init_command_queue_device_with_topology(DispatchTopology* topology);
    // Virtual coordinates of the Tensix workers whose mailboxes follow the dispatch mode: the full grid minus claimed
    // service cores and fabric mux cores.
    std::unordered_set<CoreCoord> dispatch_mode_worker_cores();
    // Points every Tensix worker back at launch slot 0 and go row 0, marks its go messages done, and fills its launch
    // message ring with empty messages in the given dispatch mode. Workers must be idle. Claimed service cores and
    // fabric mux cores are skipped, since their persistent kernels keep running across dispatch mode switches.
    void reset_worker_mailboxes(dev_msgs::dispatch_mode mode);

    void update_smc_dispatch_telemetry_for_fast_dispatch(
        uint8_t cq_id, const dispatch_telemetry_types::SMCDispatchCoreCoords& coords);
    void set_smc_dispatch_telemetry_slow_dispatch_enabled(bool enabled);
    // Puts device into reset
    bool close();

    // Program cache interface. Synchronize with worker threads before querying or
    // modifying this structure, since worker threads use this for compiling ops
    void enable_program_cache();
    void clear_program_cache();
    void disable_and_clear_program_cache();
    void set_program_cache_misses_allowed(bool allowed) { program_cache_.set_cache_misses_allowed(allowed); }
    program_cache::detail::ProgramCache& get_program_cache() { return program_cache_; }
    std::size_t num_program_cache_entries();

    HalProgrammableCoreType get_programmable_core_type(CoreCoord virtual_core) const;
    HalMemType get_mem_type_of_core(CoreCoord virtual_core) const;

    CoreCoord virtual_program_dispatch_core(uint8_t cq_id) const;

    bool is_mmio_capable() const;
    // TODO #20966: Remove these APIs
    std::shared_ptr<distributed::MeshDevice> get_mesh_device();
    void set_mesh_device(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
        this->mesh_device = mesh_device;
    };

    // Get SHM stats provider for real-time memory monitoring (used by GraphTracker)
    SharedMemoryStatsProvider* get_shm_stats_provider() const { return shm_stats_provider_.get(); }

    // Program tracking for accurate CB memory reporting
    void register_program(detail::ProgramImpl* program);
    void unregister_program(detail::ProgramImpl* program);
    uint64_t get_total_cb_allocated() const;

    // Sub-device queries (used by sub_device_manager_tracker)
    CoreRangeSet worker_cores(HalProgrammableCoreType core_type, SubDeviceId sub_device_id) const;
    uint32_t num_worker_cores(HalProgrammableCoreType core_type, SubDeviceId sub_device_id) const;
    const std::unique_ptr<AllocatorImpl>& allocator_impl() const;
    const std::unique_ptr<AllocatorImpl>& allocator_impl(SubDeviceId sub_device_id) const;
    uint32_t num_sub_devices() const;
    std::optional<DeviceAddr> lowest_occupied_compute_l1_address() const;
    std::optional<DeviceAddr> lowest_occupied_compute_l1_address(
        ttsl::Span<const SubDeviceId> sub_device_ids) const;
    SubDeviceManagerId get_active_sub_device_manager_id() const;
    SubDeviceManagerId get_default_sub_device_manager_id() const;
    SubDeviceManagerId create_sub_device_manager(
        std::initializer_list<SubDevice> sub_devices, DeviceAddr local_l1_size);
    SubDeviceManagerId create_sub_device_manager(
        ttsl::Span<const SubDevice> sub_devices, DeviceAddr local_l1_size);
    void remove_sub_device_manager(SubDeviceManagerId sub_device_manager_id);
    void load_sub_device_manager(SubDeviceManagerId sub_device_manager_id);
    void clear_loaded_sub_device_manager();
    const std::vector<SubDeviceId>& get_sub_device_ids() const;
    const std::vector<SubDeviceId>& get_sub_device_stall_group() const;
    void set_sub_device_stall_group(ttsl::Span<const SubDeviceId> sub_device_ids);
    void reset_sub_device_stall_group();

private:
    static constexpr uint32_t DEFAULT_NUM_SUB_DEVICES = 1;

    std::unique_ptr<AllocatorImpl> initialize_allocator(
        size_t l1_small_size,
        size_t trace_region_size,
        size_t worker_l1_unreserved_start,
        ttsl::Span<const std::uint32_t> l1_bank_remap = {});

    void configure_command_queue_programs(DispatchTopology* topology);

    void initialize_smc_dispatch_telemetry_control();
    void invalidate_smc_dispatch_telemetry_control();

    CoreCoord physical_worker_core_from_logical_core(const CoreCoord& logical_core) const;
    CoreCoord physical_eth_core_from_logical_core(const CoreCoord& logical_core) const;
    CoreCoord dram_core_from_dram_channel(uint32_t dram_channel, NOC noc = NOC::NOC_0) const;
    CoreCoord virtual_core_from_physical_core(const CoreCoord& physical_coord) const;

    // TODO: Remove this member in favor of passing in dependencies directly
    MetalContext* context_ = nullptr;  // Runtime state
    MetalEnv* env_;                    // Lower level state
    ChipId id_;
    std::vector<std::vector<ChipId>> tunnels_from_mmio_;

    bool initialized_ = false;
    dispatch_telemetry_types::SMCDispatchTelemetryControl smc_dispatch_telemetry_control_;

    std::vector<std::unique_ptr<Program>> command_queue_programs_;
    bool using_fast_dispatch_ = false;

    // TODO #20966: Remove this member
    std::weak_ptr<distributed::MeshDevice> mesh_device;

    // Host side of the fast-dispatch command queues: where they live, and one HostCq per hardware CQ over it.
    void create_host_cqs();
    void destroy_host_cqs();
    std::unique_ptr<CqBacking> cq_backing_;
    std::vector<std::unique_ptr<HostCq>> host_cqs_;
    uint8_t num_hw_cqs_ = 1;

    std::vector<std::unique_ptr<HWCommandQueue>> command_queues_;

    std::set<CoreCoord> ethernet_cores_;
    // Cached assignment is NOC-specific (DRAM endpoints differ per NOC) and compute-grid-specific
    // (dispatch axis / harvesting change logical worker bounds). Mutable so the const getter can fill
    // the cache. The mutex covers every read and write: callers may invoke the getter concurrently
    // through a const Device&.
    mutable std::mutex optimal_dram_bank_to_logical_worker_assignment_mutex_;
    mutable std::vector<CoreCoord> optimal_dram_bank_to_logical_worker_assignment_;
    mutable std::optional<std::uint8_t> optimal_dram_bank_to_logical_worker_assignment_noc_;
    mutable std::optional<CoreCoord> optimal_dram_bank_to_logical_worker_assignment_grid_size_;

    std::vector<int32_t> dram_bank_offset_map_;
    std::vector<int32_t> l1_bank_offset_map_;
    std::vector<uint16_t> dram_bank_to_noc_xy_;
    std::vector<uint16_t> l1_bank_to_noc_xy_;
    std::shared_ptr<Buffer> dram_debug_buffer_;

    program_cache::detail::ProgramCache program_cache_;


    std::unique_ptr<AllocatorImpl> default_allocator_;

    // Shared memory statistics provider (for real-time memory monitoring)
    std::unique_ptr<class SharedMemoryStatsProvider> shm_stats_provider_;

    // Program tracking for CB memory reporting
    std::unordered_set<detail::ProgramImpl*> active_programs_;
    mutable std::mutex active_programs_mutex_;
};

}  // namespace tt::tt_metal
