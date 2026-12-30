// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <hostdevcommon/common_values.hpp>
#include <hostdevcommon/dispatch_telemetry_types.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/context/context_types.hpp"
#include "impl/dispatch/hardware_command_queue.hpp"
#include "llrt/hal/generated/dev_msgs.hpp"
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include "impl/trace/trace_buffer.hpp"
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/utils/program_cache.hpp>
#include <tt-metalium/experimental/device.hpp>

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

namespace experimental {
class DispatchContext;
}  // namespace experimental

// Shared by a Device and the programs that allocated CBs on it. A program pins the lifetime while it uses the Device
// (without holding the mutex across callbacks), and Device::close / ~Device mark it dead and wait for in-flight pins
// on other threads to finish before tearing down service-core state, the allocator, or the Device. Closing a device on
// a thread that already holds a pin (e.g. from a GraphTracker callback) is not supported and fails with TT_FATAL.
struct DeviceLifetime {
    struct Pin {
        std::shared_ptr<DeviceLifetime> lifetime;
        std::thread::id owner_thread;

        Pin() = default;
        Pin(std::shared_ptr<DeviceLifetime> lt, std::thread::id tid) : lifetime(std::move(lt)), owner_thread(tid) {}
        ~Pin() {
            if (lifetime != nullptr) {
                lifetime->release(owner_thread);
            }
        }
        Pin(const Pin&) = delete;
        Pin& operator=(const Pin&) = delete;
        Pin(Pin&& other) noexcept :
            lifetime(std::exchange(other.lifetime, nullptr)), owner_thread(other.owner_thread) {}
        Pin& operator=(Pin&& other) noexcept {
            if (this != &other) {
                if (lifetime != nullptr) {
                    lifetime->release(owner_thread);
                }
                lifetime = std::exchange(other.lifetime, nullptr);
                owner_thread = other.owner_thread;
            }
            return *this;
        }
        explicit operator bool() const { return lifetime != nullptr; }
    };

    static Pin try_pin(const std::weak_ptr<DeviceLifetime>& weak) {
        auto shared = weak.lock();
        if (shared == nullptr) {
            return {};
        }
        const auto tid = std::this_thread::get_id();
        std::lock_guard lock(shared->mutex);
        if (!shared->alive) {
            return {};
        }
        ++shared->active_users;
        ++shared->thread_pins[tid];
        return Pin(std::move(shared), tid);
    }

    bool is_pinned_by_current_thread() const {
        const auto tid = std::this_thread::get_id();
        std::lock_guard lock(mutex);
        return thread_pins.contains(tid);
    }

    void close_and_wait() {
        const auto tid = std::this_thread::get_id();
        std::unique_lock lock(mutex);
        TT_FATAL(
            !thread_pins.contains(tid),
            "Closing a device while this thread holds a DeviceLifetime pin (e.g. from a GraphTracker callback) is "
            "not supported");
        alive = false;
        cv.wait(lock, [this] { return active_users == 0; });
    }

private:
    void release(std::thread::id tid) {
        std::lock_guard lock(mutex);
        --active_users;
        if (auto it = thread_pins.find(tid); it != thread_pins.end()) {
            if (--it->second == 0) {
                thread_pins.erase(it);
            }
        }
        if (!alive) {
            cv.notify_all();
        }
    }

    mutable std::mutex mutex;
    std::condition_variable cv;
    bool alive = true;
    size_t active_users = 0;
    std::unordered_map<std::thread::id, size_t> thread_pins;
};

// A physical PCIexpress Tenstorrent device
class Device final : public IDevice {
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

    ~Device() override;

    // TODO: Add copy/move semantics
    Device(const Device& other) = delete;
    Device& operator=(const Device& other) = delete;

    // Move constructor/assignment deleted due to active_programs_mutex_ (std::mutex is not movable)
    Device(Device&& other) noexcept = delete;
    Device& operator=(Device&& other) noexcept = delete;

    ContextId get_context_id() const { return context_->get_context_id(); }

    tt::ARCH arch() const override;

    ChipId id() const override { return id_; }
    // For a single device, build id is the same as device id
    ChipId build_id() const override { return id_; }

    uint8_t num_hw_cqs() const override { return num_hw_cqs_; }

    bool is_initialized() const override { return this->initialized_; }

    int num_dram_channels() const override;
    uint32_t l1_size_per_core() const override;
    uint32_t dram_size_per_channel() const override;
    int get_clock_rate_mhz() const override;
    CoreCoord grid_size() const override;
    CoreCoord logical_grid_size() const override;
    CoreCoord dram_grid_size() const override;

    // Given a coordinate in Virtual NOC0 Space, get the equivalent coordinate in Virtual noc_index space
    CoreCoord virtual_noc0_coordinate(uint8_t noc_index, CoreCoord coord) const override;

    std::vector<CoreCoord> worker_cores_from_logical_cores(const std::vector<CoreCoord>& logical_cores) const override;
    std::vector<CoreCoord> ethernet_cores_from_logical_cores(
        const std::vector<CoreCoord>& logical_cores) const override;
    std::vector<CoreCoord> get_optimal_dram_bank_to_logical_worker_assignment(NOC noc) const override;

    CoreCoord virtual_core_from_logical_core(const CoreCoord& logical_coord, const CoreType& core_type) const override;
    CoreCoord worker_core_from_logical_core(const CoreCoord& logical_core) const override;
    CoreCoord logical_core_from_worker_core(const CoreCoord& virtual_coord) const override;

    // Ethernet API
    CoreCoord ethernet_core_from_logical_core(const CoreCoord& logical_core) const override;
    CoreCoord logical_core_from_ethernet_core(const CoreCoord& ethernet_core) const override;
    // `skip_reserved_tunnel_cores` is ignored on BH because there are no ethernet cores used for Fast Dispatch
    // tunneling
    std::unordered_set<CoreCoord> get_active_ethernet_cores(bool skip_reserved_tunnel_cores = false) const override;
    std::unordered_set<CoreCoord> get_inactive_ethernet_cores() const override;
    // `skip_reserved_tunnel_cores` is ignored on BH because there are no ethernet cores used for Fast Dispatch
    // tunneling
    bool is_active_ethernet_core(CoreCoord logical_core, bool skip_reserved_tunnel_cores = false) const override;
    std::tuple<ChipId, CoreCoord> get_connected_ethernet_core(CoreCoord eth_core) const override;
    std::vector<CoreCoord> get_ethernet_sockets(ChipId connected_chip_id) const override;
    bool is_inactive_ethernet_core(CoreCoord logical_core) const override;

    CoreCoord compute_with_storage_grid_size() const override;

    const std::unique_ptr<Allocator>& allocator() const override;
    const std::unique_ptr<Allocator>& allocator(SubDeviceId sub_device_id) const override;

    CoreCoord logical_core_from_dram_channel(uint32_t dram_channel) const override;
    uint32_t dram_channel_from_logical_core(const CoreCoord& logical_core) const override;
    uint32_t dram_channel_from_virtual_core(const CoreCoord& virtual_core) const override;

    // Set of logical ethernet core coordinates
    // core.x represents connectivity to one other chip, i.e. cores with <x> all connect to same chip
    // core.y represents different channels along one <x>
    const std::set<CoreCoord>& ethernet_cores() const override { return this->ethernet_cores_; }

    uint32_t get_noc_unicast_encoding(uint8_t noc_index, const CoreCoord& core) const override;
    uint32_t get_noc_multicast_encoding(uint8_t noc_index, const CoreRange& cores) const override;

    SystemMemoryManager& sysmem_manager() override;
    HostCq& host_cq(uint8_t cq_id);
    CqBacking& cq_backing();
    HWCommandQueue& command_queue(uint8_t cq_id);

    // Metal trace device capture mode
    uint32_t get_trace_buffers_size() const override { return trace_buffers_size_; }
    void set_trace_buffers_size(uint32_t size) override { trace_buffers_size_ = size; }

    // Checks that the given arch is on the given pci_slot and that it's responding
    // Puts device into reset
    bool initialize(
        uint8_t num_hw_cqs,
        size_t l1_small_size,
        size_t trace_region_size,
        size_t worker_l1_size,
        ttsl::Span<const std::uint32_t> l1_bank_remap = {},
        bool minimal = false) override;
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
    bool close() override;

    // Program cache interface. Synchronize with worker threads before querying or
    // modifying this structure, since worker threads use this for compiling ops
    void enable_program_cache() override;
    void clear_program_cache() override;
    void disable_and_clear_program_cache() override;
    program_cache::detail::ProgramCache& get_program_cache() override { return program_cache_; }
    std::size_t num_program_cache_entries() override;

    HalProgrammableCoreType get_programmable_core_type(CoreCoord virtual_core) const override;
    HalMemType get_mem_type_of_core(CoreCoord virtual_core) const override;

    CoreCoord virtual_program_dispatch_core(uint8_t cq_id) const override;

    bool is_mmio_capable() const override;
    // TODO #20966: Remove these APIs
    std::shared_ptr<distributed::MeshDevice> get_mesh_device() override;
    void set_mesh_device(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
        this->mesh_device = mesh_device;
    };

    // Get SHM stats provider for real-time memory monitoring (used by GraphTracker)
    SharedMemoryStatsProvider* get_shm_stats_provider() const { return shm_stats_provider_.get(); }

    // Program tracking for accurate CB memory reporting
    void register_program(detail::ProgramImpl* program);
    void unregister_program(detail::ProgramImpl* program);
    uint64_t get_total_cb_allocated() const;
    // No longer alive once this Device starts closing or being destroyed, so a program that outlives it can tell not to
    // touch it or its allocator.
    std::weak_ptr<DeviceLifetime> lifetime() const { return lifetime_; }

    // Deprecated overrides for sub_device_manager_tracker
    CoreRangeSet worker_cores(HalProgrammableCoreType core_type, SubDeviceId sub_device_id) const override;
    uint32_t num_worker_cores(HalProgrammableCoreType core_type, SubDeviceId sub_device_id) const override;
    const std::unique_ptr<AllocatorImpl>& allocator_impl() const override;
    const std::unique_ptr<AllocatorImpl>& allocator_impl(SubDeviceId sub_device_id) const override;
    uint32_t num_sub_devices() const override;
    std::optional<DeviceAddr> lowest_occupied_compute_l1_address() const override;
    std::optional<DeviceAddr> lowest_occupied_compute_l1_address(
        ttsl::Span<const SubDeviceId> sub_device_ids) const override;
    SubDeviceManagerId get_active_sub_device_manager_id() const override;
    SubDeviceManagerId get_default_sub_device_manager_id() const override;
    SubDeviceManagerId create_sub_device_manager(
        std::initializer_list<SubDevice> sub_devices, DeviceAddr local_l1_size) override;
    SubDeviceManagerId create_sub_device_manager(
        ttsl::Span<const SubDevice> sub_devices, DeviceAddr local_l1_size) override;
    void remove_sub_device_manager(SubDeviceManagerId sub_device_manager_id) override;
    void load_sub_device_manager(SubDeviceManagerId sub_device_manager_id) override;
    void clear_loaded_sub_device_manager() override;
    const std::vector<SubDeviceId>& get_sub_device_ids() const override;
    const std::vector<SubDeviceId>& get_sub_device_stall_group() const override;
    void set_sub_device_stall_group(ttsl::Span<const SubDeviceId> sub_device_ids) override;
    void reset_sub_device_stall_group() override;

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

    uint32_t trace_buffers_size_ = 0;

    std::unique_ptr<AllocatorImpl> default_allocator_;

    // Shared memory statistics provider (for real-time memory monitoring)
    std::unique_ptr<class SharedMemoryStatsProvider> shm_stats_provider_;

    // Program tracking for CB memory reporting
    std::unordered_set<detail::ProgramImpl*> active_programs_;
    mutable std::mutex active_programs_mutex_;
    std::shared_ptr<DeviceLifetime> lifetime_ = std::make_shared<DeviceLifetime>();

    // Friend declaration for experimental API
    friend uint32_t experimental::Device::get_worker_noc_hop_distance(
        IDevice* device, const CoreCoord& logical_src, const CoreCoord& logical_dst, NOC noc);

    friend experimental::Device::CoreAtNocHops experimental::Device::get_closest_worker_to_eth_core(
        const IDevice& device, const CoreCoord& logical_eth_core, NOC noc);

    friend class experimental::DispatchContext;
};

}  // namespace tt::tt_metal
