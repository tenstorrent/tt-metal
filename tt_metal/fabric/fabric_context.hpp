// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>  // FabricType
#include <memory>
#include <map>
#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
#include "tt_metal/fabric/fabric_host_utils.hpp"
#include "tt_metal/fabric/inter_domain_mesh.hpp"
#include "tt_metal/fabric/fabric_tensix_builder.hpp"
#include "tt_metal/fabric/packet_header_types.hpp"

namespace tt::llrt {
class RunTimeOptions;
}  // namespace tt::llrt

namespace tt::tt_metal {
class Hal;
}  // namespace tt::tt_metal

namespace tt::tt_fabric {

// Forward declarations
class ControlPlane;
class FabricBuilderContext;
struct PacketHeaderConfig;

/**
 * FabricContext
 *
 * Query interface for fabric topology and configuration.
 * Owns FabricBuilderContext for build-time state (lazy initialized).
 *
 * Split design:
 * - FabricContext: Topology queries, packet specs, mesh type queries (immutable after init)
 * - FabricBuilderContext: EDM configs, per-device state, tensix config (build-time, mutable)
 */
class FabricContext {
public:
    static constexpr auto routing_directions = {
        RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z};

    // The references are held for the lifetime of this object. They are owned by the same MetalEnv
    // as control_plane, which owns this object. Constructed while control_plane is still being
    // built, so the constructor must not look up MetalContext.
    FabricContext(
        ControlPlane& control_plane,
        const tt_metal::Hal& hal,
        const tt::Cluster& cluster,
        const llrt::RunTimeOptions& rtoptions,
        tt::tt_fabric::FabricConfig fabric_config,
        const FabricRouterConfig& router_config = FabricRouterConfig{});
    ~FabricContext();

    // Non-copyable, non-movable
    FabricContext(const FabricContext&) = delete;
    FabricContext& operator=(const FabricContext&) = delete;
    FabricContext(FabricContext&&) = delete;
    FabricContext& operator=(FabricContext&&) = delete;

    // ============ Dependencies ============
    ControlPlane& get_control_plane() { return control_plane_; }
    const ControlPlane& get_control_plane() const { return control_plane_; }
    const tt_metal::Hal& get_hal() const { return hal_; }
    const tt::Cluster& get_cluster() const { return cluster_; }
    const llrt::RunTimeOptions& get_rtoptions() const { return rtoptions_; }

    // ============ Topology Queries ============
    bool is_wrap_around_mesh(MeshId mesh_id) const;
    tt::tt_fabric::Topology get_fabric_topology() const { return topology_; }
    bool is_2D_routing_enabled() const { return is_2D_routing_enabled_; }
    bool is_all_to_all_routing_enabled() const { return is_all_to_all_routing_enabled_; }
    bool is_bubble_flow_control_enabled() const { return bubble_flow_control_enabled_; }
    // Whether the ring along this direction's axis of the node's mesh needs protected (bubble) flow control: a torus
    // or ring axis, or, on an express mesh, an axis whose express chords close a protected ring. Says nothing about a
    // particular link; router_needs_deadlock_avoidance adds that.
    bool axis_has_protected_ring(
        const ControlPlane& control_plane, const FabricNodeId& fabric_node_id, eth_chan_directions direction) const;
    // Whether a router runs deadlock avoidance (bubble flow control, and first-level ACKs with it): its link is on a
    // ring (link_is_on_ring) and that axis's ring is protected (axis_has_protected_ring). The router builder, the trim
    // fast path and the fabric graph all ask this, so they agree by construction.
    bool router_needs_deadlock_avoidance(
        const ControlPlane& control_plane,
        const FabricNodeId& fabric_node_id,
        eth_chan_directions direction,
        EdgeCapability capability) const;
    bool is_ubb_galaxy() const { return is_ubb_galaxy_; }

    // ============ Mesh Type Queries ============
    // Stub: returns false for now (all meshes are compute meshes)
    // TODO: Implement when switch mesh support lands
    bool is_switch_mesh(MeshId mesh_id) const;

    // ============ Z Router Queries ============
    // Do not add a raw "does this node/mesh have a Z edge" query here. Scanning connectivity for
    // RoutingDirection::Z answers a weaker question than any of its callers actually ask:
    //   - selecting the 2D action-map format
    //                                    -> is_2D_routing_enabled(), independent of whether the mesh
    //                                       has a Z edge
    //   - sizing the VC0 downstream fan  -> get_vc0_downstream_edm_count(is_2D, express_routing_enabled)
    //   - intermesh / express edge role  -> classify_fabric_edge() and ZPortRole, per edge

    // ============ Tensix Config Query ============
    // Read from the ControlPlane at construction
    tt::tt_fabric::FabricTensixConfig get_fabric_tensix_config() const { return fabric_tensix_config_; }
    // Returns true if tensix is enabled (MUX or UDM mode)
    bool is_tensix_enabled() const { return fabric_tensix_config_ != tt::tt_fabric::FabricTensixConfig::DISABLED; }

    // Whether each router sizes its channel buffers from the channels its own wiring gives it, instead of taking the
    // fabric-wide layout: the graph builder's Blackhole builds. Tensix fabrics keep the stock builder, and channel
    // trimming (a capture, a profile or an override) names channels by their fabric-wide position.
    bool sizes_channels_per_router() const;

    // ============ Packet Specs ============
    size_t get_fabric_packet_header_size_bytes() const { return packet_header_size_bytes_; }
    size_t get_fabric_max_payload_size_bytes() const { return max_payload_size_bytes_; }
    size_t get_fabric_channel_buffer_size_bytes() const { return channel_buffer_size_bytes_; }

    // ============ Dynamic Header Sizing ============
    uint32_t get_1d_pkt_hdr_extension_words() const {
        TT_FATAL(!is_2D_routing_enabled(), "Cannot query 1D extension words in 2D routing mode");
        return routing_1d_extension_words_;
    }
    uint32_t get_2d_pkt_hdr_route_buffer_size() const {
        TT_FATAL(is_2D_routing_enabled(), "Cannot query 2D route buffer size in 1D routing mode");
        return routing_2d_buffer_size_;
    }
    // What picks the run's packet header type (visit_packet_header_type).
    PacketHeaderConfig get_packet_header_config() const;

    // Configuration-wide kernel defines. Exact 2D mesh shape is runtime routing metadata; express
    // capacity is enabled for all local kernels when any locally bound mesh uses express routing.
    // Returns empty map if routing mode is undefined.
    std::map<std::string, std::string> get_fabric_kernel_defines(const ControlPlane& control_plane) const;

    // inter-domain only
    const InterDomainMesh& get_inter_domain_mesh() const {
        TT_FATAL(inter_domain_mesh_.has_value(), "no inter-domain mesh: inter-domain is off");
        return *inter_domain_mesh_;
    }
    // Once the control plane's routing plane count is set: VC2-only links beyond it carry nothing
    void keep_vc2_links_on_planes();

    // ============ Builder Context Access ============
    // For build-time operations (config selection, per-device state, router addresses)
    // Lazy initialization on first access
    FabricBuilderContext& get_builder_context();
    const FabricBuilderContext& get_builder_context() const;
    bool has_builder_context() const { return builder_context_ != nullptr; }

    // ============ Static Utilities ============
    static tt::tt_fabric::Topology get_topology_from_config(tt::tt_fabric::FabricConfig fabric_config);

private:
    // ============ Packet Sizing Constants (Implementation Details) ============

    // Implementation limits (memory map & buffer size constraints). The header sizes fabric can choose from are in
    // packet_header_types.hpp.
    struct Limits {
        // 1D: Max hops supported by L1 memory map
        //     ROUTING_PATH_SIZE_1D = 1024 bytes / 16 bytes per entry = 64 chips max (63 hops)
        static constexpr uint32_t MAX_1D_HOPS = 63;

        // 2D: the largest action map a packet carries, the largest 2D header's route buffer
        static constexpr auto MAX_2D_ACTION_MAP_BYTES = static_cast<uint32_t>(PKT_HDR_2D_ROUTE_BUFFER_SIZES.back());
    };

    // ============ Private Implementation ============
    std::unordered_map<MeshId, bool> check_for_wrap_around_mesh(const ControlPlane& control_plane) const;
    size_t compute_packet_header_size_bytes(const ControlPlane& control_plane) const;
    size_t compute_max_payload_size_bytes(const tt_metal::Hal& hal, tt::ARCH arch) const;
    size_t validate_and_apply_packet_size(const tt_metal::Hal& hal, tt::ARCH arch, size_t requested_size) const;

    // Compute and validate routing mode from topology
    void compute_routing_mode();

    // Topology-based sizing
    uint32_t get_max_1d_hops_from_topology(const ControlPlane& control_plane) const;
    uint32_t get_max_2d_action_map_bytes_from_topology(const ControlPlane& control_plane) const;
    void compute_packet_specifications(const ControlPlane& control_plane, const tt_metal::Hal& hal, tt::ARCH arch);

    ControlPlane& control_plane_;
    const tt_metal::Hal& hal_;
    const tt::Cluster& cluster_;
    const llrt::RunTimeOptions& rtoptions_;

    tt::tt_fabric::FabricConfig fabric_config_{};
    tt::tt_fabric::FabricTensixConfig fabric_tensix_config_ = tt::tt_fabric::FabricTensixConfig::DISABLED;
    tt::tt_fabric::Topology topology_{};
    FabricRouterConfig router_config_{};

    bool is_2D_routing_enabled_ = false;
    bool is_all_to_all_routing_enabled_ = false;
    bool bubble_flow_control_enabled_ = false;
    bool is_ubb_galaxy_ = false;

    std::unordered_map<MeshId, bool> wrap_around_mesh_;

    size_t packet_header_size_bytes_ = 0;
    size_t max_payload_size_bytes_ = 0;
    size_t channel_buffer_size_bytes_ = 0;

    // Dynamic header sizing (set by compute_packet_specifications based on mode)
    uint32_t max_1d_hops_ = 0;                 // Valid only in 1D mode
    uint32_t routing_1d_extension_words_ = 0;  // Valid only in 1D mode
    uint32_t routing_2d_buffer_size_ = 0;      // Valid only in 2D mode

    uint16_t routing_mode_ = 0;  // ROUTING_MODE_UNDEFINED by default

    std::optional<InterDomainMesh> inter_domain_mesh_;

    // Builder context (lazy init on first access)
    mutable std::once_flag builder_context_init_flag_;
    mutable std::unique_ptr<FabricBuilderContext> builder_context_;
};

}  // namespace tt::tt_fabric
