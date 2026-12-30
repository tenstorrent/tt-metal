// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <optional>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include <random>

namespace tt::tt_fabric {
class FabricNodeId;
}  // namespace tt::tt_fabric

namespace tt::tt_fabric::fabric_tests {

using MeshCoordinate = tt::tt_metal::distributed::MeshCoordinate;

enum class HighLevelTrafficPattern;  // Forward declaration

// Represents a single traffic edge: source node sending to destination in a direction
// Used for tracing multicast traffic through device boundaries and computing destinations
struct TrafficEdge {
    MeshCoordinate source;
    MeshCoordinate dest;
    RoutingDirection direction{};
};

class IDeviceInfoProvider {
public:
    virtual ~IDeviceInfoProvider() = default;
    virtual FabricNodeId get_fabric_node_id(ChipId physical_chip_id) const = 0;
    virtual FabricNodeId get_fabric_node_id(const MeshCoordinate& device_coord) const = 0;
    virtual FabricNodeId get_fabric_node_id(MeshId mesh_id, const MeshCoordinate& device_coord) const = 0;
    virtual MeshCoordinate get_device_coord(const FabricNodeId& node_id) const = 0;
    virtual uint32_t get_worker_noc_encoding(tt::tt_metal::CoreCoord logical_core) const = 0;
    virtual tt::tt_metal::CoreCoord get_virtual_core_from_logical_core(tt::tt_metal::CoreCoord logical_core) const = 0;
    virtual tt::tt_metal::CoreCoord get_worker_grid_size() const = 0;
    virtual std::vector<tt::tt_metal::CoreCoord> get_available_worker_cores() const = 0;
    virtual uint32_t get_worker_id(const FabricNodeId& node_id, tt::tt_metal::CoreCoord logical_core) const = 0;
    virtual std::vector<FabricNodeId> get_local_node_ids() const = 0;
    virtual std::vector<FabricNodeId> get_global_node_ids() const = 0;
    virtual bool is_local_fabric_node_id(const FabricNodeId& id) const = 0;
    virtual uint32_t get_l1_unreserved_base() const = 0;
    virtual uint32_t get_l1_unreserved_size() const = 0;
    virtual uint32_t get_l1_alignment() const = 0;
    virtual uint32_t get_max_payload_size_bytes() const = 0;
    // A mesh device of the context the test runs in. Fabric host APIs use it to select the context, so any of the
    // fixture's devices will do.
    virtual const tt::tt_metal::distributed::MeshDevice& get_mesh_device() const = 0;
    virtual size_t get_channel_buffer_size_bytes() const = 0;
    virtual tt::tt_fabric::Topology get_fabric_topology() const = 0;
    virtual bool is_2D_routing_enabled() const = 0;
    virtual uint32_t get_device_frequency_mhz(const FabricNodeId& device_id) const = 0;
    virtual bool is_multi_mesh() const = 0;
    virtual std::unordered_map<MeshId, std::unordered_set<MeshId>> get_mesh_adjacency_map() const = 0;
    // Mesh IDs that have at least one available device, in deterministic (ascending) order.
    virtual std::vector<MeshId> get_ordered_mesh_ids() const = 0;
    virtual uint32_t get_max_connections_per_device() const = 0;

    // Data reading helpers
    virtual std::unordered_map<tt::tt_metal::CoreCoord, std::vector<uint32_t>> read_buffer_from_cores(
        const MeshCoordinate& device_coord,
        const std::vector<tt::tt_metal::CoreCoord>& cores,
        uint32_t address,
        uint32_t size_bytes) const = 0;
    virtual void zero_out_buffer_on_cores(
        const MeshCoordinate& device_coord,
        const std::vector<tt::tt_metal::CoreCoord>& cores,
        uint32_t address,
        uint32_t size_bytes) const = 0;
    virtual void write_data_to_core(
        const MeshCoordinate& device_coord,
        const tt::tt_metal::CoreCoord& cores,
        uint32_t local_args_address,
        const std::vector<uint32_t>& args) const = 0;
};

class IRouteManager {
public:
    virtual ~IRouteManager() = default;
    virtual MeshShape get_mesh_shape() const = 0;
    virtual uint32_t get_num_mesh_dims() const = 0;
    virtual bool is_degenerate_torus_axis(uint32_t dim) const = 0;
    virtual bool wrap_around_mesh(FabricNodeId node) const = 0;
    virtual std::vector<FabricNodeId> get_dst_node_ids_from_hops(
        FabricNodeId src_node_id,
        std::unordered_map<RoutingDirection, uint32_t>& hops,
        ChipSendType chip_send_type) const = 0;
    virtual std::unordered_map<RoutingDirection, uint32_t> get_hops_to_chip(
        FabricNodeId src_node_id, FabricNodeId dst_node_id) const = 0;
    virtual bool are_devices_linear(const std::vector<FabricNodeId>& node_ids) const = 0;
    virtual std::vector<std::pair<FabricNodeId, FabricNodeId>> get_all_to_all_unicast_pairs() const = 0;
    virtual std::vector<std::pair<FabricNodeId, FabricNodeId>> get_all_to_one_unicast_pairs(
        uint32_t device_idx) const = 0;
    virtual std::vector<std::pair<FabricNodeId, FabricNodeId>> get_full_device_random_pairs(
        std::mt19937& gen) const = 0;
    virtual std::unordered_map<RoutingDirection, uint32_t> get_full_mcast_hops(
        const FabricNodeId& src_node_id) const = 0;
    virtual uint32_t get_full_line_mcast_hops(RoutingDirection direction) const = 0;
    virtual std::unordered_map<RoutingDirection, uint32_t> get_unidirectional_linear_mcast_hops(
        const FabricNodeId& src_node_id, uint32_t dim) const = 0;
    virtual std::vector<std::pair<FabricNodeId, FabricNodeId>> get_neighbor_exchange_pairs() const = 0;
    virtual std::vector<std::pair<FabricNodeId, FabricNodeId>> get_non_wrap_around_ring_pairs(
        const std::vector<FabricNodeId>& device_ids) const = 0;
    virtual std::vector<std::pair<FabricNodeId, FabricNodeId>> get_directional_neighbor_pairs(
        const std::vector<FabricNodeId>& device_ids, bool is_galaxy) const = 0;
    virtual std::optional<std::pair<FabricNodeId, FabricNodeId>> get_wrap_around_mesh_ring_neighbors(
        const FabricNodeId& src_node, const std::vector<FabricNodeId>& devices) const = 0;
    virtual std::unordered_map<RoutingDirection, uint32_t> get_wrap_around_mesh_full_or_half_ring_mcast_hops(
        const FabricNodeId& src_node_id,
        const FabricNodeId& dst_node_forward_id,
        const FabricNodeId& dst_node_backward_id,
        HighLevelTrafficPattern pattern_type) const = 0;
    virtual std::unordered_map<RoutingDirection, uint32_t> get_full_or_half_ring_mcast_hops(
        const FabricNodeId& src_node_id, HighLevelTrafficPattern pattern_type, uint32_t dim) const = 0;
    virtual std::vector<std::unordered_map<RoutingDirection, uint32_t>> split_multicast_hops(
        const std::unordered_map<RoutingDirection, uint32_t>& hops) const = 0;
    virtual FabricNodeId get_random_unicast_destination(FabricNodeId src_node_id, std::mt19937& gen) const = 0;
    virtual RoutingDirection get_forwarding_direction(
        const FabricNodeId& src_node_id, const FabricNodeId& dst_node_id) const = 0;
    virtual RoutingDirection get_forwarding_direction(
        const std::unordered_map<RoutingDirection, uint32_t>& hops) const = 0;
    // NESW only. Z is not supported by this overload because a chip can have Z-link
    // neighbors in multiple meshes, so collapsing a direction to a single neighbor is
    // undefined. For Z (and any case where the destination is known), use the
    // (src, dst, direction) overload below. For direction-only enumeration of physical
    // links, query ControlPlane::get_active_fabric_eth_channels_in_direction() directly.
    virtual std::vector<uint32_t> get_forwarding_link_indices_in_direction(
        const FabricNodeId& src_node_id, const RoutingDirection& direction) const = 0;
    virtual FabricNodeId get_mcast_start_node_id(
        const FabricNodeId& src_node_id, const std::unordered_map<RoutingDirection, uint32_t>& hops) const = 0;
    virtual std::pair<std::unordered_map<RoutingDirection, uint32_t>, uint32_t> get_sync_hops_and_val(
        const FabricNodeId& src_device, const std::vector<FabricNodeId>& devices) const = 0;
    // Z-safe: resolves link indices for the specific (src, dst) pair.
    virtual std::vector<uint32_t> get_forwarding_link_indices_in_direction(
        const FabricNodeId& src_node_id, const FabricNodeId& dst_node_id, const RoutingDirection& direction) const = 0;
    virtual std::optional<FabricNodeId> get_neighbor_node_id_or_nullopt(
        const FabricNodeId& src_node_id, const RoutingDirection& direction) const = 0;
    virtual FabricNodeId get_neighbor_node_id(
        const FabricNodeId& src_node_id, const RoutingDirection& direction) const = 0;
    virtual std::vector<FabricNodeId> get_all_neighbor_node_ids(
        const FabricNodeId& src_node_id, const RoutingDirection& direction) const = 0;
    virtual std::unordered_map<RoutingDirection, uint32_t> get_hops_to_nearest_neighbors(
        const FabricNodeId& src_node_id) const = 0;
    virtual uint32_t get_max_num_links() const = 0;
    virtual bool validate_num_links_supported(uint32_t num_links) const = 0;
    virtual void validate_single_hop(const std::unordered_map<RoutingDirection, uint32_t>& hops) const = 0;

    // Trace traffic through device boundaries for bandwidth profiling.
    // Returns a map of (device_id -> direction -> traffic_count) representing
    // how much traffic crosses each device boundary in each direction.
    // Handles both unicast (dimension-order routing) and multicast (trunk-and-spine pattern).
    virtual std::map<FabricNodeId, std::map<RoutingDirection, uint32_t>> trace_traffic_per_boundary(
        const FabricNodeId& src_node_id,
        const std::unordered_map<RoutingDirection, uint32_t>& hops,
        ChipSendType chip_send_type) const = 0;
};

// The directions in which a sender's packets for one traffic config leave its chip. Each direction (with the sender's
// link and VC) names the router channel the sender connects to, directly or through a mux. hops are the config's hops
// when it has them, and dst_node_id is its first destination.
std::vector<RoutingDirection> get_sender_outgoing_directions(
    const IRouteManager& route_manager,
    const FabricNodeId& src_node_id,
    const std::optional<std::unordered_map<RoutingDirection, uint32_t>>& hops,
    const FabricNodeId& dst_node_id,
    ChipSendType chip_send_type,
    bool is_2D_routing_enabled,
    tt::tt_fabric::Topology topology);

class IDistributedContextManager {
public:
    virtual ~IDistributedContextManager() = default;

private:
    virtual uint32_t get_randomized_master_seed() const = 0;
    virtual void barrier() const = 0;
};

}  // namespace tt::tt_fabric::fabric_tests
