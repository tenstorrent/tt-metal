// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "hostdevcommon/fabric_common.h"
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_target_device.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <tuple>
#include <unordered_map>
#include <filesystem>
#include <unordered_set>
#include <vector>

#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/cluster_descriptor.hpp>
#include <tt-umd/system_memory/sysmem_buffer.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/io_window_config.hpp>
#include <tt-umd/soc_descriptor.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include <tt-umd/types/cluster_types.hpp>
#include <tt-umd/types/host_memory.hpp>

namespace tt {
namespace llrt {
class RunTimeOptions;
}
namespace tt_fabric {
class ControlPlane;
class FabricNodeId;
}  // namespace tt_fabric
namespace tt_metal {
class Hal;
}
}  // namespace tt

using tt_target_dram = std::tuple<int, int, int>;

namespace tt {

enum class EthRouterMode : uint32_t {
    IDLE = 0,
    FABRIC_ROUTER = 1,
};

class Cluster {
public:
    // TODO: #21245: Remove these workaround APIs and instead refactor UMD component out of Cluster
    static tt::tt_metal::ClusterType get_cluster_type_from_cluster_desc(
        const llrt::RunTimeOptions& rtoptions, const umd::ClusterDescriptor* cluster_desc = nullptr);
    static bool is_base_routing_fw_enabled(tt::tt_metal::ClusterType cluster_type);
    // Non-Quasar .so simulators and builds with ip_layout.yaml return an empty target set,
    // leaving chip discovery and TT_VISIBLE_DEVICES filtering to UMD.
    // Other builds, including Quasar .so simulators without a layout, target chip 0.
    static std::unordered_set<ChipId> simulator_target_devices(
        const std::filesystem::path& simulator_dir, tt::ARCH arch);
    Cluster& operator=(const Cluster&) = delete;
    Cluster& operator=(Cluster&& other) noexcept = delete;
    Cluster(const Cluster&) = delete;
    Cluster(Cluster&& other) noexcept = delete;

    Cluster(llrt::RunTimeOptions& rtoptions);
    ~Cluster();

    std::unordered_map<ChipId, EthCoord> get_user_chip_ethernet_coordinates() const;
    size_t number_of_user_devices() const;
    std::set<ChipId> user_exposed_chip_ids() const;

    size_t number_of_devices() const { return this->driver_->get_target_device_ids().size(); }

    std::set<ChipId> all_chip_ids() const { return this->driver_->get_target_device_ids(); };

    std::set<ChipId> mmio_chip_ids() const { return this->driver_->get_target_mmio_device_ids(); }

    size_t number_of_pci_devices() const { return this->driver_->get_target_mmio_device_ids().size(); }

    std::set<ChipId> all_pci_chip_ids() const { return this->driver_->get_target_mmio_device_ids(); }

    umd::ClusterDescriptor* get_cluster_desc() const;

    const std::unique_ptr<tt::umd::Cluster>& get_driver() const;

    // WH B0 unconditionally, BH with ETH FW >= 1.9.0.
    bool supports_ethernet_link_retraining() const;

    // Sets the HAL to be used for this Cluster
    void set_hal(const tt_metal::Hal* hal);

    // TODO: UMD will eventually consolidate ethernet coordinates and unique ids, we can remove the ethernet coord
    // getter after that change is in
    const std::unordered_map<ChipId, uint64_t>& get_unique_chip_ids() const {
        return this->get_cluster_desc()->get_chip_unique_ids();
    }

    // Returns map of logical chip ID to PCIe device ID
    const std::unordered_map<ChipId, ChipId>& get_chips_with_mmio() const {
        return this->get_cluster_desc()->get_chips_with_mmio();
    }

    std::unordered_map<ChipId, EthCoord> get_all_chip_ethernet_coordinates() const;

    ChipId get_physical_chip_id_from_eth_coord(const EthCoord& eth_coord) const;

    ARCH arch() const { return this->arch_; }

    const metal_SocDescriptor& get_soc_desc(ChipId chip) const;
    // Narrows the DRAM cores Metal takes on `chip` (metal_SocDescriptor::restrict_metal_dram_cores). Call before
    // anything reads get_metal_dram_cores.
    void restrict_metal_dram_cores(ChipId chip, const std::vector<tt::tt_metal::CoreCoord>& translated_cores);
    tt::tt_metal::CoreCoord get_virtual_coordinate_from_logical_coordinates(
        ChipId chip_id, tt::tt_metal::CoreCoord logical_coord, const CoreType& core_type) const;
    tt::tt_metal::CoreCoord get_virtual_coordinate_from_physical_coordinates(
        ChipId chip_id, tt::tt_metal::CoreCoord physical_coord) const;
    tt_cxy_pair get_virtual_coordinate_from_logical_coordinates(
        tt_cxy_pair logical_coordinate, const CoreType& core_type) const;
    tt::tt_metal::CoreCoord get_physical_coordinate_from_logical_coordinates(
        ChipId chip_id, tt::tt_metal::CoreCoord logical_coord, const CoreType& core_type, bool no_warn = false) const;
    const std::unordered_set<tt::tt_metal::CoreCoord>& get_virtual_worker_cores(ChipId chip_id) const;
    const std::unordered_set<tt::tt_metal::CoreCoord>& get_virtual_eth_cores(ChipId chip_id) const;
    IpVariant get_quasar_ip_variant() const;

    uint32_t get_harvesting_mask(ChipId chip) const {
        return this->driver_->get_soc_descriptor(chip).get_harvesting_masks().tensix_harvesting_mask;
    }

    uint16_t get_bus_id(ChipId chip) const;

    std::optional<int> get_physical_slot(ChipId chip) const;

    //! device driver and misc apis
    std::optional<tt::umd::SemVer> get_ethernet_firmware_version() const;

    void deassert_risc_reset_at_core(
        const tt_cxy_pair& core, const tt::umd::RiscType& soft_resets, bool staggered_start = true) const;
    void assert_risc_reset_at_core(const tt_cxy_pair& core, const tt::umd::RiscType& soft_resets) const;

    void write_dram_vec(
        const void* mem_ptr,
        uint32_t sz_in_bytes,
        ChipId device_id,
        int dram_view,
        uint64_t addr,
        std::optional<tt::umd::IoOrdering> ordering = std::nullopt,
        tt::umd::SysmemBuffer* pinned_src = nullptr) const;
    void read_dram_vec(void* mem_ptr, uint32_t sz_in_bytes, ChipId device_id, int dram_view, uint64_t addr) const;

    // Without an explicit ordering, writes to DRAM cores are Relaxed and all others Strict. Large writes can go through
    // PCIe DMA instead of MMIO, see Hal::get_dma_write_min_bytes. Relaxed writes are not ordered against any other
    // write until a barrier.
    // If `pinned_src` is a mapping of this chip that holds all of [mem_ptr, mem_ptr + sz_in_bytes), a DMA write reads
    // straight from it instead of being copied through the driver's bounce buffer.
    void write_core(
        const void* mem_ptr,
        uint32_t sz_in_bytes,
        tt_cxy_pair core,
        uint64_t addr,
        std::optional<tt::umd::IoOrdering> ordering = std::nullopt,
        tt::umd::SysmemBuffer* pinned_src = nullptr) const;

    // Access physical noc coordinates. Does write without effects of write combining. On a remote chip a payload
    // that lies in L1 or a DRAM bank goes out as a block; anything else keeps register-width writes.
    void write_core_immediate(const void* mem_ptr, uint32_t sz_in_bytes, tt_cxy_pair core, uint64_t addr) const;

    // Write to core without effects of write combining
    template <typename DType>
    void write_core_immediate(
        ChipId device_id, const tt::tt_metal::CoreCoord& core, const std::span<DType>& hex_vec, uint64_t addr) const {
        write_core_immediate(hex_vec.data(), hex_vec.size() * sizeof(DType), tt_cxy_pair(device_id, core), addr);
    }

    // Write to core without effects of write combining
    template <typename DType>
    void write_core_immediate(
        ChipId device_id, const tt::tt_metal::CoreCoord& core, const std::vector<DType>& hex_vec, uint64_t addr) const {
        write_core_immediate(hex_vec.data(), hex_vec.size() * sizeof(DType), tt_cxy_pair(device_id, core), addr);
    }

    // Write span to core
    template <typename DType>
    void write_core(
        ChipId device_id, const tt::tt_metal::CoreCoord& core, const std::span<DType>& hex_vec, uint64_t addr) const {
        write_core(hex_vec.data(), hex_vec.size() * sizeof(DType), tt_cxy_pair(device_id, core), addr);
    }

    // Write vector to core
    template <typename DType>
    void write_core(
        ChipId device_id, const tt::tt_metal::CoreCoord& core, const std::vector<DType>& hex_vec, uint64_t addr) const {
        write_core(hex_vec.data(), hex_vec.size() * sizeof(DType), tt_cxy_pair(device_id, core), addr);
    }

    void read_core(void* mem_ptr, uint32_t size_in_bytes, tt_cxy_pair core, uint64_t addr) const;

    void read_core(std::vector<uint32_t>& data, uint32_t size_in_bytes, tt_cxy_pair core, uint64_t addr) const;

    template <typename DType = uint32_t>
    [[nodiscard]] std::vector<DType> read_core(
        ChipId chip, const tt::tt_metal::CoreCoord& core, uint64_t addr, uint32_t size) const {
        std::vector<DType> read_hex_vec;
        read_core(read_hex_vec, size, tt_cxy_pair(chip, core), addr);
        return read_hex_vec;
    }

    // NOC multicast write wrappers
    void noc_multicast_write(
        const void* mem_ptr, uint32_t sz_in_bytes, tt_cxy_pair core_start, tt_cxy_pair core_end, uint64_t addr) const;
    void noc_multicast_write(
        const void* mem_ptr,
        uint32_t sz_in_bytes,
        ChipId chip_id,
        tt::tt_metal::CoreCoord core_start,
        tt::tt_metal::CoreCoord core_end,
        uint64_t addr) const;

    std::uint32_t get_numa_node_for_device(uint32_t device_id) const {
        // Simulation/mock/emule chips do not have host NUMA affinity; UMD throws if queried.
        if (this->target_type_ != tt::TargetDevice::Silicon) {
            return 0;
        }
        uint32_t mmio_device_id = this->get_associated_mmio_device(device_id);
        return driver_->get_numa_node_for_pcie_device(mmio_device_id);
    }

    void write_reg(const std::uint32_t* mem_ptr, tt_cxy_pair target, uint64_t addr) const;
    void read_reg(std::uint32_t* mem_ptr, tt_cxy_pair target, uint64_t addr) const;

    void write_sysmem(
        const void* vec, uint32_t size_in_bytes, uint64_t addr, ChipId src_device_id, uint16_t channel) const;
    void read_sysmem(void* vec, uint32_t size_in_bytes, uint64_t addr, ChipId src_device_id, uint16_t channel) const;

    void advance_device_execution(ChipId device_id) const;

    // System memory buffer allocation methods
    std::unique_ptr<tt::umd::SysmemBuffer> allocate_sysmem_buffer(
        ChipId device_id, size_t sysmem_buffer_size, bool map_to_noc = false) const;
    std::unique_ptr<tt::umd::SysmemBuffer> map_sysmem_buffer(
        ChipId device_id,
        void* buffer,
        size_t sysmem_buffer_size,
        bool map_to_noc = false,
        tt::umd::DeviceBufferAccess device_access = tt::umd::DeviceBufferAccess::READ_WRITE) const;

    int get_device_aiclk(const ChipId& chip_id) const;

    uint32_t get_arc_timer_heartbeat(const ChipId& chip_id) const;
    bool is_arc_telemetry_available(const ChipId& chip_id) const;

    void dram_barrier(ChipId chip_id) const;
    void l1_barrier(ChipId chip_id) const;
    // Barrier on just these L1 cores, given as virtual coordinates. An empty set is a no-op.
    void l1_barrier(ChipId chip_id, const std::set<tt::tt_metal::CoreCoord>& virtual_cores) const;

    uint32_t get_num_host_channels(ChipId device_id) const;
    uint32_t get_host_channel_size(ChipId device_id, uint32_t channel) const;
    // Returns address in host space
    void* host_dma_address(uint64_t offset, ChipId src_device_id, uint16_t channel) const;
    uint64_t get_pcie_base_addr_from_device(ChipId chip_id) const;

    // Ethernet cluster api
    // Returns set of device ids connected via ethernet
    std::unordered_set<ChipId> get_ethernet_connected_device_ids(ChipId chip_id) const;

    // Returns whether `logical_core` has an eth link to a core on a connected chip
    // Cores that connect to another cluster will show up as connected
    bool is_ethernet_link_up(ChipId chip_id, const tt::tt_metal::CoreCoord& logical_core) const;

    // Returns connected ethernet core on the other chip
    // If the core is connected to a device not accessible through this Cluster, it will assert
    std::tuple<ChipId, tt::tt_metal::CoreCoord> get_connected_ethernet_core(
        std::tuple<ChipId, tt::tt_metal::CoreCoord> eth_core) const;

    // Returns connected ethernet core on the other chip that is not managed by this Cluster
    std::tuple<uint64_t, tt::tt_metal::CoreCoord> get_connected_ethernet_core_to_remote_mmio_device(
        std::tuple<ChipId, tt::tt_metal::CoreCoord> eth_core) const;

    // Returns a ethernet sockets between local chip and remote chip
    // get_ethernet_sockets(a, b)[0] is connected to get_ethernet_sockets(b, a)[0]
    std::vector<tt::tt_metal::CoreCoord> get_ethernet_sockets(ChipId local_chip, ChipId remote_chip) const;
    // Converts logical ethernet core coord to physical ethernet core coord
    tt::tt_metal::CoreCoord ethernet_core_from_logical_core(
        ChipId chip_id, const tt::tt_metal::CoreCoord& logical_core) const;

    // Returns virtual eth coord from channel
    tt::tt_metal::CoreCoord get_virtual_eth_core_from_channel(ChipId chip_id, int channel) const;

    // Internal routing for SD and FD enables launching user ethernet kernels and FD tunneling for all devices in the
    // cluster. When using multiple devices in a cluster, this should be the flow:
    //       auto unit_meshes = MeshDevice::create_unit_meshes({0, 1});
    //       set_internal_routing_info_for_ethernet_cores(true);
    //       set_internal_routing_info_for_ethernet_cores(false);
    //       unit_meshes.clear();  // or let RAII close them / MeshDevice::close
    void set_internal_routing_info_for_ethernet_cores(
        const tt::tt_fabric::ControlPlane& control_plane,
        bool enable_internal_routing,
        const std::vector<ChipId>& target_mmio_devices = {}) const;

    const std::unordered_map<ChipId, std::unordered_map<EthernetChannel, std::tuple<ChipId, EthernetChannel>>>&
    get_ethernet_connections() const {
        return this->get_cluster_desc()->get_ethernet_connections();
    }

    // TODO: unify uint64_t with ChipUID
    const std::unordered_map<ChipId, std::unordered_map<EthernetChannel, std::tuple<uint64_t, EthernetChannel>>>&
    get_ethernet_connections_to_remote_devices() const {
        return this->get_cluster_desc()->get_ethernet_connections_to_remote_devices();
    }

    // Returns MMIO device ID (logical) that controls given `device_id`. If `device_id` is MMIO device it is returned.
    ChipId get_associated_mmio_device(ChipId device_id) const {
        return this->get_cluster_desc()->get_closest_mmio_capable_chip(device_id);
    }

    uint16_t get_assigned_channel_for_device(ChipId device_id) const {
        return this->device_to_host_mem_channel_.at(device_id);
    }

    // Returns collection of devices that are controlled by the specified MMIO device inclusive of the MMIO device
    const std::unordered_set<ChipId>& get_devices_controlled_by_mmio_device(ChipId mmio_device_id) const;

    // Returns map of connected chip ids to active ethernet cores
    std::unordered_map<ChipId, std::vector<tt::tt_metal::CoreCoord>> get_ethernet_cores_grouped_by_connected_chips(
        ChipId chip_id) const;

    // Returns vector of unique tunnels originating from mmio device.
    // Each vector entry is another vector of remote devices on that tunnel.
    std::vector<std::vector<ChipId>> get_tunnels_from_mmio_device(ChipId mmio_chip_id) const {
        return this->tunnels_from_mmio_device.at(mmio_chip_id);
    }

    // Configures ethernet cores for fabric routers depending on whether fabric is enabled
    void configure_ethernet_cores_for_fabric_routers(
        tt_fabric::FabricConfig fabric_config, std::optional<uint8_t> num_routing_planes = std::nullopt);

    // Wormhole silicon only. Restricts the ethernet cores UMD uses for host transfers to the remote (non-MMIO) chips
    // behind this MMIO chip to the given channels. UMD does not lock its core list against in-flight remote transfers,
    // so call this before any other thread (e.g. the watcher) can access remote chips.
    void configure_ethernet_cores_for_remote_transfers(
        ChipId mmio_chip_id, const std::set<tt_fabric::chan_id_t>& eth_chans);

    // Returns whether we are running on Legacy Galaxy.
    bool is_galaxy_cluster() const;

    // Returns whether the Cluster instance is running on UBB Galaxy.
    bool is_ubb_galaxy() const;

    static bool is_ubb_galaxy(tt::tt_metal::ClusterType cluster_type) {
        return cluster_type == tt::tt_metal::ClusterType::BLACKHOLE_GALAXY ||
               cluster_type == tt::tt_metal::ClusterType::GALAXY;
    }

    // Returns Wormhole chip board type.
    BoardType get_board_type(ChipId chip_id) const;

    // Returns whether IOMMU is enabled on the system (cached at init time)
    bool is_iommu_enabled() const;
    // Returns whether D2H sockets must use the hugepage fallback: the host can't pin device-visible memory (no 64-bit
    // PCIe addressing and no IOMMU).
    bool needs_d2h_hugepage_fallback() const;
    // Returns whether device-read-only page pinning is available.
    bool is_read_only_page_pinning_supported() const;

    tt::tt_metal::ClusterType get_cluster_type() const;

    tt::TargetDevice get_target_device_type() const { return this->target_type_; }

    /// Returns true if target device is Mock or Emulated (both skip firmware/dispatch).
    bool is_mock_or_emulated() const {
        return this->target_type_ == tt::TargetDevice::Mock || this->target_type_ == tt::TargetDevice::Emule;
    }

    /// Returns true if the devices run metal's fast-dispatch kernels and command queues: silicon, the simulator,
    /// and emulated chips opened in fast dispatch. Decided once, when the cluster is created.
    bool runs_dispatch_firmware() const;

    bool is_base_routing_fw_enabled() const;

    // Get all fabric ethernet cores
    std::set<tt_fabric::chan_id_t> get_fabric_ethernet_channels(
        const tt::tt_fabric::ControlPlane& control_plane, ChipId chip_id) const;

    // Get fabric ethernet cores connecting src to dst
    std::vector<tt::tt_metal::CoreCoord> get_fabric_ethernet_routers_between_src_and_dest(
        ChipId src_id, ChipId dst_id) const;

    bool is_worker_core(const tt::tt_metal::CoreCoord& core, ChipId chip_id) const;
    bool is_ethernet_core(const tt::tt_metal::CoreCoord& core, ChipId chip_id) const;
    bool is_dram_core(const tt::tt_metal::CoreCoord& core, ChipId chip_id) const;
    bool is_dispatch_core(const tt::tt_metal::CoreCoord& core, ChipId chip_id) const;
    tt::tt_metal::CoreCoord get_logical_ethernet_core_from_virtual(ChipId chip, tt::tt_metal::CoreCoord core) const;

    // These two functions should be removed in favor of direct translation.
    std::unordered_map<int, int> get_worker_logical_to_virtual_x(ChipId chip_id) const;
    std::unordered_map<int, int> get_worker_logical_to_virtual_y(ChipId chip_id) const;

    const std::unordered_map<tt::tt_metal::CoreCoord, int32_t>& get_virtual_routing_to_profiler_flat_id(
        ChipId chip_id) const;

    std::uint32_t get_ubb_asic_id(ChipId physical_chip_id) const;

    // TODO: move to separate system descriptor class
    // return enum for connection type, Internal, QSFP, Other, Unknown
    bool is_external_cable(ChipId physical_chip_id, tt::tt_metal::CoreCoord eth_core) const;

    uint32_t get_alignment_requirements(ChipId chip_id, uint32_t size_in_bytes) const;

    const std::unordered_set<tt::tt_metal::CoreCoord>& get_eth_cores_with_frequent_retraining(ChipId chip_id) const {
        return this->frequent_retrain_cores_.at(chip_id);
    }

    // Re-runs UMD topology discovery and rebuilds ethernet_sockets_ and frequent_retrain_cores_.
    // Call after link retraining to allow continued operation without restarting the process.
    void rediscover_ethernet_links();

    // Drops this process's power vote (GDDR, Tensix, L2CPU) and AICLK on its PCIe chips; other processes' votes still
    // count. Put the Tensix cores in reset first: a read of a gated tile hangs the NoC. Silicon only.
    void release_device_power();
    // Undoes release_device_power(): cancels a scheduled release first, then claims power, waits for DRAM training and
    // raises AICLK. No-op unless released.
    void claim_device_power();
    bool is_device_power_released() const { return device_power_released_; }
    // Calls release_device_power() after `delay_ms` on a background thread, unless claim_device_power() or another
    // schedule cancels it first; at once on this thread for 0. The hook set by set_power_release_hook() runs first,
    // under the release lock, and can skip the release by returning false. The hook must not call back into the
    // schedule, cancel or claim functions.
    void schedule_device_power_release(uint32_t delay_ms);
    // Cancels a scheduled release and waits for its thread.
    void cancel_device_power_release();
    // Around fork(): suspend cancels a scheduled release and remembers its deadline; resume schedules it again.
    void suspend_device_power_release();
    void resume_device_power_release();
    // Sets the hook run before a scheduled release.
    void set_power_release_hook(const void* owner, std::function<bool()> hook);
    // Clears the hook if `owner` set it, and runs `while_held` under the release lock, so a release can't gate the
    // chips while it runs.
    void clear_power_release_hook(const void* owner, const std::function<void()>& while_held);

    const std::unordered_map<tt::tt_metal::CoreCoord, EthRouterMode>& get_eth_routing_info(ChipId chip_id) const {
        return this->device_eth_routing_info_.at(chip_id);
    }

private:
    void detect_arch_and_target();
    void generate_cluster_descriptor();
    void initialize_device_drivers();
    void assert_risc_reset();
    void assign_mem_channels_to_devices(ChipId mmio_device_id, const std::unordered_set<ChipId>& controlled_device_ids);
    void open_driver(const bool& skip_driver_allocs = false);
    void start_driver(umd::DeviceParams& device_params) const;
    void validate_harvesting_masks() const;

    // Apply the TT_METAL_TDP_LIMIT_WATTS override to every local ASIC. No-op when it is unset.
    void apply_tdp_limit_override();
    // Here, not in MetalContext: the cluster outlives contexts, and the next one to open a device must claim power.
    std::atomic<bool> device_power_released_ = false;
    // A scheduled release: the thread waits on the condition variable for the deadline or a cancel, then runs the hook
    // and the release under power_release_mutex_. power_release_thread_mutex_ (taken first) serialises starting and
    // joining the thread.
    void run_power_release_locked();
    void schedule_device_power_release_locked(uint32_t delay_ms);
    void cancel_device_power_release_locked();
    std::mutex power_release_thread_mutex_;
    std::mutex power_release_mutex_;
    std::condition_variable power_release_cv_;
    std::thread power_release_thread_;
    bool power_release_cancelled_ = false;
    std::optional<std::chrono::steady_clock::time_point> power_release_deadline_;
    std::optional<std::chrono::steady_clock::time_point> suspended_power_release_deadline_;
    const void* power_release_hook_owner_ = nullptr;
    std::function<bool()> power_release_hook_;

    void get_metal_desc_from_tt_desc();
    void generate_virtual_to_umd_coord_mapping();
    void generate_virtual_to_profiler_flat_id_mapping();

    // Reserves ethernet cores in cluster for tunneling
    void initialize_ethernet_cores_router_mode();

    void initialize_ethernet_sockets();

    // Disable ethernet cores that retrain
    // This should be removed when we handle retraining or dropped links in control plane properly
    void disable_ethernet_cores_with_retrain();

    // Set tunnels from mmio
    void set_tunnels_from_mmio_device();

    bool dma_available(ChipId chip_id) const;
    bool use_dma_read(ChipId chip_id, uint32_t sz_in_bytes, uint64_t addr) const;
    bool use_dma_write(ChipId chip_id, uint32_t sz_in_bytes, uint64_t addr, tt::umd::IoOrdering ordering) const;

    ARCH arch_{tt::ARCH::Invalid};
    TargetDevice target_type_{0};
    bool runs_dispatch_firmware_ = false;

    // There is a single device driver for all connected chips. It might contain multiple MMIO devices/cards.
    std::unique_ptr<tt::umd::Cluster> driver_;

    // Cached system IOMMU status to avoid slow queries at MeshDevice construction
    bool iommu_enabled_ = false;
    // Cached device-read-only pinning support. Reading the KMD version parses sysfs, and this is queried once per
    // tensor shard on the transfer path, so it must not be recomputed per call.
    bool read_only_page_pinning_supported_ = false;

    // There is an entry for every device that can be targeted (MMIO and remote)
    std::unordered_map<ChipId, metal_SocDescriptor> sdesc_per_chip_;

    // Data Structures Tracking Virtual Coordinates
    std::unordered_map<tt_cxy_pair, tt_cxy_pair> virtual_to_umd_coord_mapping_;
    std::unordered_map<ChipId, std::unordered_set<tt::tt_metal::CoreCoord>> virtual_worker_cores_;
    std::unordered_map<ChipId, std::unordered_set<tt::tt_metal::CoreCoord>> virtual_dispatch_cores_;
    std::unordered_map<ChipId, std::unordered_set<tt::tt_metal::CoreCoord>> virtual_eth_cores_;
    std::unordered_map<ChipId, std::unordered_set<tt::tt_metal::CoreCoord>> virtual_dram_cores_;
    std::unordered_map<ChipId, std::unordered_set<tt::tt_metal::CoreCoord>> virtual_dram_hw_cores_;
    std::unordered_map<ChipId, std::unordered_set<tt::tt_metal::CoreCoord>> virtual_pcie_cores_;
    std::unordered_map<BoardType, std::unordered_map<tt::tt_metal::CoreCoord, int32_t>>
        virtual_routing_to_profiler_flat_id_;
    std::unordered_map<ChipId, std::unordered_set<tt::tt_metal::CoreCoord>> frequent_retrain_cores_;
    // Flag to tell whether we are on a TG type of system.
    // If any device has to board type of GALAXY, we are on a TG cluster.
    tt::tt_metal::ClusterType cluster_type_ = tt::tt_metal::ClusterType::INVALID;

    // Reserves specified number of ethernet cores for fabric routers
    void reserve_ethernet_cores_for_fabric_routers(uint8_t num_routing_planes);

    // Releases all reserved ethernet cores for fabric routers
    void release_ethernet_cores_for_fabric_routers();

    // Tunnels setup in cluster
    std::map<ChipId, std::vector<std::vector<ChipId>>> tunnels_from_mmio_device;

    // Currently, each device is mapped to its own channel in host memory to enable fast dispatch
    // Channels are unique within a group of devices all controlled by a particular MMIO device
    // For example:
    //      Two N300 cards where MMIO device IDs are 0, 1 and R chips are 2, 3
    //      0 L controls 2 R and 1 L controls 3 R then, device_to_host_mem_channel_:
    //          0 -> 0
    //          2 -> 1
    //          1 -> 0
    //          3 -> 1
    std::unordered_map<ChipId, uint16_t> device_to_host_mem_channel_;

    // Mapping of each devices' ethernet routing mode
    std::unordered_map<ChipId, std::unordered_map<tt::tt_metal::CoreCoord, EthRouterMode>> device_eth_routing_info_;

    std::unordered_map<ChipId, std::unordered_map<ChipId, std::vector<tt::tt_metal::CoreCoord>>> ethernet_sockets_;

    uint32_t routing_info_addr_ = 0;
    uint32_t retrain_count_addr_ = 0;
    uint8_t num_nocs_ = 0;

    // Cluster depends on RunTimeOptions and Hal to set up, but they're all initialized/accessed by MetalContext, so
    // keep a local reference for init.
    const llrt::RunTimeOptions& rtoptions_;
    const tt_metal::Hal* hal_ = nullptr;
};

}  // namespace tt

std::ostream& operator<<(std::ostream& os, const tt_target_dram& dram);
