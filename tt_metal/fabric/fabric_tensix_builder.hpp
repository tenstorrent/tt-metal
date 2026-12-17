// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <set>
#include <vector>
#include <memory>
#include <unordered_map>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/program.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_tensix_builder_impl.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>

namespace tt::tt_metal {
class Device;
}  // namespace tt::tt_metal

namespace tt::tt_fabric {

// Core type enum for fabric tensix datamover
enum class FabricTensixCoreType : uint32_t {
    MUX = 0,  // BRISC - runs MUX kernel
};

}  // namespace tt::tt_fabric

// Hash function for FabricTensixCoreType to use as unordered_map key
namespace std {
template <>
struct hash<tt::tt_fabric::FabricTensixCoreType> {
    size_t operator()(const tt::tt_fabric::FabricTensixCoreType& id) const { return static_cast<size_t>(id); }
};
}  // namespace std

namespace tt::tt_fabric {

class FabricContext;

// Runtime-session state that FabricTensixDatamoverConfig needs, gathered by the MetalContext that opens the
// devices. Read only during construction; the config must not keep references to it.
struct FabricTensixSessionInputs {
    std::vector<tt::tt_metal::Device*> active_devices;
    // Logical tensix cores reserved for fabric mux and for dispatch mux; identical on every device.
    std::vector<tt::tt_metal::CoreCoord> logical_fabric_mux_cores;
    std::vector<tt::tt_metal::CoreCoord> logical_dispatch_mux_cores;
};

class FabricTensixDatamoverConfig {
public:
    // fabric_context owns this config (through its FabricBuilderContext) and outlives it.
    FabricTensixDatamoverConfig(const FabricContext& fabric_context, const FabricTensixSessionInputs& inputs);

    // Getters for core and channel configuration
    size_t get_num_configs_per_core() const { return num_configs_per_core_; }
    size_t get_num_riscs_per_core() const { return num_used_riscs_per_tensix_; }
    size_t get_num_buffers_per_channel() const { return num_buffers_per_channel_; }
    size_t get_buffer_size_bytes_full_size_channel() const { return buffer_size_bytes_full_size_channel_; }

    // Get base L1 address for a core type
    size_t get_base_l1_address(FabricTensixCoreType core_id) const;

    // Get NOC coordinates for ethernet channel (requires device)
    std::pair<uint32_t, uint32_t> get_noc_xy(tt::tt_metal::IDevice* device, uint32_t eth_chan_id) const;

    // Get channel base address for mux channel ID
    size_t get_channels_base_address(FabricTensixCoreType core_id, size_t tensix_channel_id) const;

    // Get the core type for a given ethernet channel on a specific device
    FabricTensixCoreType get_core_id_for_channel(ChipId device_id, uint32_t eth_chan_id) const;

    // Get the core for a given ethernet channel on a specific device
    tt::tt_metal::CoreCoord get_core_for_channel(ChipId device_id, uint32_t eth_chan_id) const;

    // Get the config for a specific core type (returns base config pointer)
    std::shared_ptr<FabricTensixDatamoverBaseConfig> get_config(FabricTensixCoreType core_id) const;

    // Check if a core type is active (has channels)
    bool is_core_id_active(FabricTensixCoreType core_id) const;

    // Get translated fabric mux cores
    const std::unordered_set<tt::tt_metal::CoreCoord>& get_translated_fabric_or_dispatch_mux_cores() const {
        return translated_fabric_or_dispatch_mux_cores_;
    }

    const std::unordered_set<tt::tt_metal::CoreCoord>& get_translated_fabric_mux_cores() const {
        return translated_fabric_mux_cores_;
    }

    const std::unordered_set<tt::tt_metal::CoreCoord>& get_translated_dispatch_mux_cores() const {
        return translated_dispatch_mux_cores_;
    }

    // Wrapper APIs for config access - takes channel_id and core_id
    size_t get_local_flow_control_semaphore_address(uint32_t channel_id, FabricTensixCoreType core_id) const;

    size_t get_connection_semaphore_address(uint32_t channel_id, FabricTensixCoreType core_id) const;

    size_t get_worker_conn_info_base_address(uint32_t channel_id, FabricTensixCoreType core_id) const;

    size_t get_buffer_index_semaphore_address(uint32_t channel_id, FabricTensixCoreType core_id) const;

    size_t get_channel_credits_stream_id(uint32_t channel_id, FabricTensixCoreType core_id) const;

    std::pair<uint32_t, uint32_t> get_termination_address_and_signal(FabricTensixCoreType core_id) const;

private:
    const FabricContext& fabric_context_;

    std::vector<tt::tt_metal::CoreCoord> logical_fabric_mux_cores_;
    std::vector<tt::tt_metal::CoreCoord> logical_dispatch_mux_cores_;
    std::unordered_set<tt::tt_metal::CoreCoord> translated_fabric_mux_cores_;
    std::unordered_set<tt::tt_metal::CoreCoord> translated_dispatch_mux_cores_;
    std::unordered_set<tt::tt_metal::CoreCoord> translated_fabric_or_dispatch_mux_cores_;

    // based on the number of channels used, get the number of risc needed per tensix
    size_t num_used_riscs_per_tensix_{};

    // Configuration parameters
    size_t num_configs_per_core_{};
    size_t num_channels_for_mux_{};  // Number of channels for MUX configuration
    size_t num_buffers_per_channel_{};
    size_t buffer_size_bytes_full_size_channel_{};
    size_t space_per_risc_{};  // L1 space allocated per RISC

    // Base L1 addresses for each RISC ID, [risc id] -> [base addr] mapping
    std::unordered_map<FabricTensixCoreType, size_t> base_l1_addresses_;

    // [device_id][eth chan] -> [core index] mapping for round-robin assignment
    std::unordered_map<ChipId, std::unordered_map<size_t, size_t>> eth_chan_to_core_index_;

    // [device_id][eth chan] -> [core type] mapping
    std::unordered_map<ChipId, std::unordered_map<size_t, FabricTensixCoreType>> eth_chan_to_core_id_;

    // Configs per core type, [core type] -> [config] mapping
    std::unordered_map<FabricTensixCoreType, std::shared_ptr<FabricTensixDatamoverBaseConfig>> configs_;

    // Channel type configuration maps (sorted by ChannelTypes enum)
    // [channel type] -> [number of channels of that type]
    std::map<ChannelTypes, uint32_t> mux_channel_counts_;
    // [channel type] -> [number of buffers per channel of that type]
    std::map<ChannelTypes, uint32_t> mux_channel_buffer_counts_;

    // Cached min/max ethernet channels across all devices
    size_t min_eth_channels_ = 0;
    size_t max_eth_channels_ = 0;

    // Dispatch link info (same for all devices, calculated once in find_min_max_eth_channels)
    uint32_t dispatch_link_idx_ = 0;
    bool has_dispatch_tunnel_ = false;

    // Number of non-dispatch routing planes (excluding dispatch link if present)
    size_t num_non_dispatch_routing_planes_ = 0;

    // Helper methods for initialization

    /**
     * Computes the minimum and maximum number of non-dispatch active ethernet channels
     * across all active devices in the system.
     *
     * For each device, this function:
     * 1. Gathers active fabric ethernet channels in each routing direction
     * 2. Filters out channels reserved for dispatch tunnels
     * 3. Counts the remaining non-dispatch channels
     *
     * The results are stored in min_eth_channels_ and max_eth_channels_ member variables,
     * which are later used by calculate_buffer_allocations() to determine buffer sizing
     * and channel configuration.
     */
    void find_min_max_eth_channels(const std::vector<tt_metal::Device*>& all_active_devices);

    /**
     * Builds per-device channel mappings using real ethernet channel IDs.
     *
     * For each device, creates round-robin mapping of ethernet channels to tensix cores,
     * populating eth_chan_to_core_index_ and eth_chan_to_core_id_ maps.
     */
    void build_per_device_channel_mappings(const std::vector<tt_metal::Device*>& all_active_devices);

    bool initialize_channel_mappings(const FabricTensixSessionInputs& inputs);
    void calculate_buffer_allocations();
    void create_configs();

    // Helper methods for config creation
    std::shared_ptr<FabricTensixDatamoverMuxConfig> create_mux_config(FabricTensixCoreType core_id);

    // The mux's channel counts: the topology's router channels and one worker channel
    std::map<ChannelTypes, uint32_t> calculate_mux_channel_counts() const;
};

/**
 * FabricTensixDatamoverBuilder
 * - Top-level builder for the fabric's tensix mux (FabricTensixConfig::MUX)
 */
class FabricTensixDatamoverBuilder : public FabricDatamoverBuilderBase {
public:
    // Static builder method called from topology to construct a tensix builder
    static FabricTensixDatamoverBuilder build(
        const FabricContext& fabric_context,
        tt::tt_metal::IDevice* device,
        tt::tt_metal::Program& program,
        tt::tt_fabric::FabricNodeId local_fabric_node_id,
        tt::tt_fabric::FabricNodeId remote_fabric_node_id,
        uint32_t ethernet_channel_id,
        eth_chan_directions direction,
        std::vector<bool>&& sender_channel_injection_flags);

    // Create and compile the mux kernel
    void create_and_compile(tt::tt_metal::Program& program);

    // Build connection to fabric channel - returns connection specs for EDMs to connect to this mux
    tt::tt_fabric::SenderWorkerAdapterSpec build_connection_to_fabric_channel(uint32_t channel_id) const override;

    // Getters - delegate to mux builder (primary builder)
    uint32_t get_noc_x() const;
    uint32_t get_noc_y() const;
    eth_chan_directions get_direction() const;

    void append_upstream_routers_noc_xy(uint32_t noc_x, uint32_t noc_y);

private:
    // Set injection channel flags for bubble flow control (takes ownership via move)
    // Called internally by build() method
    void set_sender_channel_injection_flags_from_vector(std::vector<bool>&& flags);
    // Private constructor - use build() factory method
    FabricTensixDatamoverBuilder(
        std::unique_ptr<FabricTensixDatamoverMuxBuilder> mux_builder,
        const tt::tt_metal::CoreCoord& logical_core,
        tt::tt_fabric::FabricNodeId local_fabric_node_id,
        tt::tt_fabric::FabricNodeId remote_fabric_node_id,
        uint32_t noc_x,
        uint32_t noc_y,
        eth_chan_directions direction);

    std::unique_ptr<FabricTensixDatamoverMuxBuilder> mux_builder_;

    // Builder properties
    tt::tt_metal::CoreCoord logical_core_;
    tt::tt_fabric::FabricNodeId local_fabric_node_id_;
    tt::tt_fabric::FabricNodeId remote_fabric_node_id_;
};

}  // namespace tt::tt_fabric
