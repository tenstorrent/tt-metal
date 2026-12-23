// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <array>
#include <unordered_set>

// UMD: EthCoord is a UMD type alias used in the private method
// get_physical_chip_id_from_eth_coord(). No tt-metalium equivalent exists yet.
#include "tt_metal/fabric/routing_table_generator.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include "tt_metal/fabric/link_health.hpp"
#include <hostdevcommon/fabric_common.h>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/vocabulary/device_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt_stl/span.hpp>

#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tt {

class Cluster;
struct EthCoord;

namespace umd {
class ClusterDescriptor;
class TTDevice;
struct CoreCoord;
}  // namespace umd

namespace llrt {
class RunTimeOptions;
}

}  // namespace tt

namespace tt::tt_metal {

class Hal;

class PhysicalSystemDescriptor;

}  // namespace tt::tt_metal

namespace tt::tt_fabric {

class TopologyMapper;
class FabricFlatAddressRoutingTableGenerator;

// TODO: remove this once UMD provides API for UBB ID and bus ID
struct UbbId {
    std::uint32_t tray_id;
    std::uint32_t asic_id;
};

uint16_t get_bus_id(tt::umd::ClusterDescriptor& cluster_desc, ChipId chip_id);
UbbId get_ubb_id(tt::umd::ClusterDescriptor& cluster_desc, ChipId chip_id);

class FabricContext;

// In multi-host context, APIs parameterized with MeshScope, can return
// results for local mesh or global mesh.
enum class MeshScope {
    LOCAL,
    GLOBAL,
};

// Gather record for one physical inter-mesh cable channel. The logical routing direction is
// intentionally NOT stored here: assignment is deferred to rank 0's round-robin allocator
// (pair_logical_intermesh_ports), which sees both endpoints of every cable and assigns a
// port_id on each side. Only physical facts are carried: the cable's connection_hash (its
// symmetric identity, equal on both endpoint meshes), the exit chip on the sending mesh, and
// the resolved peer FabricNodeId on the destination mesh.
struct PortDescriptor {
    std::size_t connection_hash = 0;
    ChipId src_chip = 0;
    FabricNodeId dst_node{MeshId{0}, 0};
};

// Stores the gathered inter-mesh cable records between the src mesh and its neighbor meshes.
// Keyed src_mesh -> neighbor_mesh -> one PortDescriptor per physical cable channel.
using PortDescriptorTable = std::unordered_map<MeshId, std::unordered_map<MeshId, std::vector<PortDescriptor>>>;

class ExpressMeshRings;

class ControlPlane {
public:
    // Create control plane with auto-discovery
    explicit ControlPlane(
        const ::tt::Cluster& cluster,
        const ::tt::llrt::RunTimeOptions& rtoptions,
        const ::tt::tt_metal::Hal& hal,
        const tt_metal::distributed::multihost::DistributedContext& distributed_context,
        const tt_metal::FabricSettings& config = {});

    // Create control plane with custom mesh graph descriptor
    explicit ControlPlane(
        const ::tt::Cluster& cluster,
        const ::tt::llrt::RunTimeOptions& rtoptions,
        const ::tt::tt_metal::Hal& hal,
        const tt_metal::distributed::multihost::DistributedContext& distributed_context,
        const std::string& mesh_graph_desc_file,
        const tt_metal::FabricSettings& config = {});

    // Create control plane with custom mesh graph descriptor and logical mesh chip id to physical chip id mapping
    explicit ControlPlane(
        const ::tt::Cluster& cluster,
        const ::tt::llrt::RunTimeOptions& rtoptions,
        const ::tt::tt_metal::Hal& hal,
        const tt_metal::distributed::multihost::DistributedContext& distributed_context,
        const std::string& mesh_graph_desc_file,
        const std::map<FabricNodeId, ChipId>& logical_mesh_chip_id_to_physical_chip_id_mapping,
        const tt_metal::FabricSettings& config = {});

    ~ControlPlane();

    // Printing functions
    void print_routing_tables() const;
    void print_ethernet_channels() const;
    void print_active_ethernet_connections() const;
    void print_all_ethernet_connections() const;

    // Converts chip level routing tables to per ethernet channel
    bool fabric_uses_flat_addressing() const;
    void configure_routing_tables_for_fabric_flat_address();
    void configure_routing_tables_for_fabric_ethernet_channels();
    // Routing information and telemetry for this host's chips: topology only, written before the routers are built.
    // The worker connection table is not part of it (write_worker_connection_tables_to_all_chips).
    void write_routing_tables_to_all_chips() const;
    void write_fabric_telemetry_to_all_chips(const FabricNodeId& fabric_node_id) const;

    // The worker connection table of one of this host's chips, as it would be written to its Tensix cores: one entry
    // and valid bit per router eth channel. `worker` goes to fabric mux cores (or to every core when the tensix
    // extension is off), `dispatcher` to dispatch mux cores, `tensix` to plain worker cores.
    struct WorkerConnectionTables {
        FabricNodeId node{MeshId{0}, 0};
        ChipId physical_chip_id = 0;
        tt::tt_fabric::tensix_fabric_connections_l1_info_t worker{};
        tt::tt_fabric::tensix_fabric_connections_l1_info_t dispatcher{};
        tt::tt_fabric::tensix_fabric_connections_l1_info_t tensix{};
    };
    // Every chip of this host that the routing pass covers, in its order. Touches no device.
    std::vector<WorkerConnectionTables> compute_worker_connection_tables() const;
    // Writes each of this host's chips' whole worker connection table once, then waits for the writes to land. Called
    // once per fabric launch in real initialization, after the routers are built and their layouts exchanged, before
    // any router or worker kernel is configured.
    void write_worker_connection_tables_to_all_chips() const;

    // Return mesh_id, chip_id from physical chip id
    FabricNodeId get_fabric_node_id_from_physical_chip_id(ChipId physical_chip_id) const;
    // Return physical chip id from fabric node id
    ChipId get_physical_chip_id_from_fabric_node_id(const FabricNodeId& fabric_node_id) const;
    // Non-fatal variant for optional remote-node metadata.
    std::optional<ChipId> try_get_physical_chip_id_from_fabric_node_id(const FabricNodeId& fabric_node_id) const;
    // Return user physical mesh ids
    std::vector<MeshId> get_user_physical_mesh_ids() const;

    // Queries for the MeshId(s) and MeshHostRankId owned by the local rank. A vector of MeshIds allows
    // a single host to bind to multiple meshes.
    std::vector<MeshId> get_local_mesh_id_bindings() const;
    MeshHostRankId get_local_host_rank_id_binding() const;
    MeshCoordinate get_local_mesh_offset() const;

    // Queries that are MeshScope-aware (i.e. return results for local mesh or global mesh)
    MeshShape get_physical_mesh_shape(MeshId mesh_id, MeshScope scope = MeshScope::GLOBAL) const;
    MeshCoordinateRange get_coord_range(MeshId mesh_id, MeshScope scope = MeshScope::GLOBAL) const;

    // Initializes distributed contexts for each mesh; for host-to-host communication.
    void initialize_distributed_contexts();

    // Returns distributed context for `mesh_id`.
    // Throws if `mesh_id` is unknown.
    const std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext>& get_distributed_context(
        MeshId mesh_id) const;

    // Returns the distributed context with only one host.
    const std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext>& get_host_local_context() const;

    // Return valid ethernet channels on the specified routing plane
    std::vector<chan_id_t> get_valid_eth_chans_on_routing_plane(
        FabricNodeId fabric_node_id, routing_plane_id_t routing_plane_id) const;

    // Return path from device to device in the fabric.
    // Constraints:
    // - src_fabric_node_id must be local to the host on which this ControlPlane is running.
    // - If dst_fabric_node_id is not local to the current host, the path will end at a local
    // fabric node routing to the remote cluster.
    std::vector<std::pair<FabricNodeId, chan_id_t>> get_fabric_route(
        FabricNodeId src_fabric_node_id, FabricNodeId dst_fabric_node_id, chan_id_t src_chan_id) const;

    // Returns the direction in which the data should be forwarded from the src to reach the dest
    std::optional<RoutingDirection> get_forwarding_direction(
        FabricNodeId src_fabric_node_id, FabricNodeId dst_fabric_node_id) const;

    // Canonical logical route between two chips of one mesh, reconstructed by following the next-hop
    // relation. Not a substitute for get_fabric_route(), which is conditioned on a source channel.
    std::vector<FabricNodeId> get_canonical_intramesh_route(
        FabricNodeId src_fabric_node_id, FabricNodeId dst_fabric_node_id) const;

    // Whether the mesh has a validated express-ring topology. Mesh-scoped; per-line link liveness is
    // not represented.
    bool express_routing_enabled(MeshId mesh_id) const;

    // Whether a protected ring family covers this node along the given dimension. Ring state is only
    // derived for meshes with express links, so check express_routing_enabled before relying on this.
    // Per-node by design: answers false for a leaf. Never wire this into
    // FabricContext::axis_has_protected_ring -- that flag also gates first-level ACK and the credit path, so
    // a per-node answer would elide the guard on leaf chips. The per-mesh axis query below is the one
    // that feeds it.
    bool has_protected_ring(FabricNodeId fabric_node_id, RoutingDimension dimension) const;

    // The mesh's rings, which the queries below answer from. Empty for a mesh without express links: axis_topology()
    // covers every mesh. A view into this control plane.
    ExpressMeshRings express_mesh_rings(MeshId mesh_id) const;

    // Whether the edge leaving `local` in `egress` belongs to a protected ring.
    bool is_protected_ring_edge(FabricNodeId local, RoutingDirection egress) const;

    // The ring a direction rides: the express decomposition for a hop on the express axis (including Z),
    // the ordinary orthogonal ring otherwise. Null when the mesh has no such ring. Public because the multicast reverse
    // trees are built from it off the control plane -- a host that must open one connection per canonical root output
    // has to run the same encoder the worker runs, and that needs this topology.
    const AxisRouteTopology* ring_for_direction(MeshId mesh_id, RoutingDirection direction) const;

    // The topology governing `axis` (0 = Y, 1 = X) of this mesh: express chords where declared for
    // that axis, the ordinary ring where the axis closes, else the plain line. Never null for a 2D
    // mesh with a non-degenerate axis.
    //
    // Prefer this over ring_for_direction() for anything that needs a per-axis tree. The latter is
    // null on a non-express mesh (Y) or a non-closing dimension (X), and a null topology silently
    // yields an empty multicast map rather than an error.
    const AxisRouteTopology* axis_topology(MeshId mesh_id, int axis) const;

    // For traffic arriving at `local` from its `ingress` neighbor and leaving toward its `egress` one,
    // whether both hops ride one oriented view of the same ring, i.e. it stays on the ring it is on.
    bool are_same_directed_ring_edges(FabricNodeId local, RoutingDirection ingress, RoutingDirection egress) const;

    // For that same turn, whether a non-transit ring acquisition is permitted. A crossing into the
    // family that may continue is terminal and returns false.
    bool continuation_allowed(FabricNodeId local, RoutingDirection ingress, RoutingDirection egress) const;

    // Does the axis that `axis_direction` belongs to (N/S/Z select Y, E/W select X) carry any
    // protected ring anywhere in this mesh?
    //
    // Used to decide whether a router compiles in protected flow control at all, which is a property
    // of the axis rather than of one chip. Asking the per-node question instead would disable the
    // guard on leaf chips, and that flag also gates first-level ACK and the credit path, so the
    // effect would reach beyond flow control.
    bool mesh_has_protected_ring_in_axis_of(MeshId mesh_id, RoutingDirection axis_direction) const;

    // Return eth channels that can forward the data from src to dest.
    // This will be a subset of the active routers in a given direction since some channels could be
    // reserved along the way for tunneling etc.
    std::vector<chan_id_t> get_forwarding_eth_chans_to_chip(
        FabricNodeId src_fabric_node_id, FabricNodeId dst_fabric_node_id) const;
    std::vector<chan_id_t> get_forwarding_eth_chans_to_chip(
        FabricNodeId src_fabric_node_id, FabricNodeId dst_fabric_node_id, RoutingDirection forwarding_direction) const;

    ttsl::Span<const ChipId> get_intra_chip_neighbors(
        FabricNodeId src_fabric_node_id, RoutingDirection routing_direction) const;
    std::unordered_map<MeshId, std::vector<ChipId>> get_chip_neighbors(
        FabricNodeId src_fabric_node_id, RoutingDirection routing_direction) const;

    routing_plane_id_t get_routing_plane_id(FabricNodeId fabric_node_id, chan_id_t eth_chan_id) const;

    size_t get_num_active_fabric_routers(FabricNodeId fabric_node_id) const;

    // Number of active ethernet channels, but these may not be participating in active routing planes
    // (in other words, they are not participating in fabric traffic)
    std::vector<chan_id_t> get_active_fabric_eth_channels_in_direction(
        FabricNodeId fabric_node_id, RoutingDirection routing_direction) const;
    // Return the active routing planes in a given direction.
    std::vector<chan_id_t> get_active_fabric_eth_routing_planes_in_direction(
        FabricNodeId fabric_node_id, RoutingDirection routing_direction) const;

    // Number of routing planes usable for workload traffic in a given direction: the live (post-health-check)
    // routing plane count minus any planes that have been reserved.
    size_t get_num_usable_routing_planes(FabricNodeId fabric_node_id, RoutingDirection routing_direction) const;

    // The routing plane count every router of this fabric shares: the fewest live planes in any direction, across all
    // hosts. A link beyond it carries no fabric traffic (VC2 over an inter-domain domain routes on exactly this many).
    // nullopt when no router has an N/S/E/W port (every mesh is one chip): the control plane then bounds no plane.
    std::optional<size_t> get_domain_routing_plane_count() const;

    // Reserve `num_reserved` routing planes in `routing_direction` from `fabric_node_id` so they are excluded
    // from the usable count. Not intended as a query API. Set semantics: the latest call wins, so repeated
    // invocation during fabric re-init is idempotent (reserving 0 is a no-op).
    void reserve_routing_planes(FabricNodeId fabric_node_id, RoutingDirection routing_direction, size_t num_reserved);

    std::set<std::pair<chan_id_t, eth_chan_directions>> get_active_fabric_eth_channels(
        FabricNodeId fabric_node_id) const;

    struct EthLink {
        chan_id_t chan = 0;
        tt::tt_metal::AsicID peer_asic{0};
        chan_id_t peer_chan = 0;
    };
    // includes cables to chips outside the job
    std::vector<EthLink> get_unused_eth_links(FabricNodeId fabric_node_id) const;

    // Peer fabric node (and its Ethernet channel) connected to `fabric_node_id` on `chan_id` via one physical hop
    // (intra-mesh or inter-mesh).
    std::optional<std::pair<FabricNodeId, chan_id_t>> try_get_connected_mesh_chip_chan_ids(
        FabricNodeId fabric_node_id, chan_id_t chan_id) const;

    // Fatal variant for callers that require a complete physical-link mapping.
    std::pair<FabricNodeId, chan_id_t> get_connected_mesh_chip_chan_ids(
        FabricNodeId fabric_node_id, chan_id_t chan_id) const;

    eth_chan_directions get_eth_chan_direction(FabricNodeId fabric_node_id, int chan) const;
    // TODO: remove this converter, we should consolidate the directions here
    eth_chan_directions routing_direction_to_eth_direction(RoutingDirection direction) const;

    RoutingDirection eth_direction_to_routing_direction(eth_chan_directions direction) const;

    tt::tt_fabric::fabric_connection_info_t get_host_rdma_connection_info(
        FabricNodeId fabric_node_id, chan_id_t eth_chan) const;
    // The connection of a local worker to a built router: the worker table's entry, edm_direction left unset
    tt::tt_fabric::fabric_connection_info_t get_worker_connection_info(
        FabricNodeId fabric_node_id, chan_id_t eth_chan) const;
    // A producer's connection to one of a built router's VC0 sender channels, from that router's own layout.
    // edm_direction left unset
    tt::tt_fabric::fabric_connection_info_t get_router_connection_info(
        FabricNodeId fabric_node_id, chan_id_t eth_chan, uint32_t sender_channel) const;

    // Return ethernet channels on a chip that face external meshes (inter-mesh exit nodes)
    std::vector<chan_id_t> get_intermesh_facing_eth_chans(FabricNodeId fabric_node_id) const;
    // Return ethernet channels on a chip that face other chips within the same mesh (intra-mesh)
    std::vector<chan_id_t> get_intramesh_facing_eth_chans(FabricNodeId fabric_node_id) const;

    FabricContext& get_fabric_context() const;

    // Get all fabric defines for kernel compilation (used by tt_metal.cpp)
    std::map<std::string, std::string> get_fabric_kernel_defines() const;

    void clear_fabric_context();

    // Returns set of logical active ethernet coordinates on chip
    // If skip_reserved_cores is true, will return cores that dispatch is not using,
    // intended for users to grab available eth cores for testing
    // `skip_reserved_cores` is ignored on BH because there are no ethernet cores used for Fast Dispatch
    // tunneling
    std::unordered_set<tt::tt_metal::CoreCoord> get_active_ethernet_cores(
        ChipId chip_id, bool skip_reserved_cores = false) const;
    std::unordered_set<tt::tt_metal::CoreCoord> get_inactive_ethernet_cores(ChipId chip_id) const;

    // Collect router port directions map from all hosts via MPI and merge into local map
    void collect_and_merge_router_port_directions_from_all_hosts();

    // Get the mesh graph from the control plane
    const MeshGraph& get_mesh_graph() const;

    // Get the logical node id to mesh id and mesh host rank id mapping
    const std::unordered_map<tt_metal::distributed::multihost::Rank, std::pair<MeshId, MeshHostRankId>>&
    get_global_logical_bindings() const;

    // Check if the physical system supports the specified fabric configuration
    // Returns true if valid, false otherwise.
    bool is_fabric_config_valid(tt::tt_fabric::FabricConfig fabric_config) const;

    // Returns true if any of the local mesh bindings correspond to a switch mesh
    bool is_local_host_on_switch_mesh() const;

    // Returns physical chip IDs for all devices belonging to switch meshes on this host
    // Returns empty vector if no switch meshes are on this host
    std::vector<ChipId> get_switch_mesh_device_ids() const;

    tt::tt_metal::AsicID get_asic_id_from_fabric_node_id(const FabricNodeId& fabric_node_id) const;
    const tt::tt_metal::PhysicalSystemDescriptor& get_physical_system_descriptor() const;

    /// Topology mapper for fabric node ↔ physical ASIC / host bindings (used by routing and pipeline layout).
    const TopologyMapper& get_topology_mapper() const;

    // Factory system descriptor / link health.
    //
    // Everything here answers as if the system were healthy when no factory descriptor is configured,
    // which is the state every caller is in today: there is nothing that says what *should* be cabled, so
    // there is nothing a missing cable can be missing from. Flags are false, collections empty, and
    // is_link_healthy is true.

    // Whether a factory system descriptor was configured and ingested. When false, nothing below reports
    // anything.
    //
    // Also the switch that closes STRICT's abort paths: with a factory descriptor, a missing or short
    // connection is recorded rather than fatal, because recording it is the entire point. Without one,
    // STRICT is unchanged.
    bool has_factory_descriptor() const;

    // Non-null only when a factory descriptor was ingested. Prefer the forwarders below for the common
    // queries; this is for callers that need the full query surface.
    const experimental::LinkHealth* get_link_health() const;

    // Whether fabric routed around a factory-expected cable that is not there. Distinct from
    // has_factory_descriptor(): a descriptor whose cables are all present does not reroute.
    bool fsd_rerouting_active() const;

    bool is_link_healthy(FabricNodeId fabric_node_id, chan_id_t chan) const;
    const std::vector<experimental::LinkInfo>& get_downed_links() const;
    const std::vector<experimental::LinkInfo>& get_unused_downed_links() const;

    // The downed links on this host that the cluster also reports ethernet-down for. A record here is one
    // this rank confirmed with the hardware rather than only inferred from the descriptors.
    const std::vector<experimental::LinkInfo>& get_locally_unhealthy_links() const;

    // Recompute the comparison against the current live descriptor. No-op without a factory descriptor.
    // Invalidates every reference handed out by the accessors above.
    void refresh_connectivity_diff();

    // Exit fabric nodes on `src_mesh_id` with inter-mesh connectivity to `dst_mesh_id` (as assigned during intermesh
    // setup). Inter-mesh connectivity is merged across hosts during setup, so multi-host runs can query any mesh pair
    // with connectivity (empty when there is no inter-mesh link for that pair).
    std::vector<FabricNodeId> get_exit_fabric_node_ids_between_meshes(MeshId src_mesh_id, MeshId dst_mesh_id) const;

    // For each inter-mesh link from `src_mesh_id` to `dst_mesh_id`, the exit `FabricNodeId` on the source mesh and
    // the peer `FabricNodeId` on the destination mesh (cabled pair). Vectors are sorted by `pair.first` so link
    // indices align with `get_exit_fabric_node_ids_between_meshes(src_mesh_id, dst_mesh_id)`.
    std::vector<std::pair<FabricNodeId, FabricNodeId>> get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(
        MeshId src_mesh_id, MeshId dst_mesh_id) const;

    // Getters
    const tt_metal::FabricSettings& get_fabric_settings() const { return config_; }
    FabricConfig get_fabric_config() const { return config_.fabric_config; }
    FabricReliabilityMode get_fabric_reliability_mode() const { return config_.reliability_mode; }
    FabricTensixConfig get_fabric_tensix_config() const { return config_.fabric_tensix_config; }
    FabricUDMMode get_fabric_udm_mode() const { return config_.fabric_udm_mode; }
    FabricRouterConfig get_fabric_router_config() const { return config_.router_config; }
    FabricManagerMode get_fabric_manager_mode() const { return config_.fabric_manager; }

private:
    // Check if the provided mesh is local to this host
    bool is_local_mesh(MeshId mesh_id) const;

    // Meshes this process owns: config_.mesh_id, or every mesh in the mesh graph for a single-process run
    // (single-host multi-mesh, used by tests), since no other process exists to own them.
    std::vector<MeshId> owned_mesh_ids() const;

    void init_control_plane(
        const std::string& mesh_graph_desc_file,
        std::optional<std::reference_wrapper<const std::map<FabricNodeId, ChipId>>>
            logical_mesh_chip_id_to_physical_chip_id_mapping = std::nullopt);

    void init_control_plane_auto_discovery();

    // Validates this process's own mesh binding (config_.mesh_id / host_rank) against the mesh graph descriptor and
    // checks the FabricSettings of every rank: that each rank's mesh_id / host_rank exist in the mesh graph
    // descriptor, that ranks of a logical mesh share one FabricConfig, and that all other settings are identical on
    // every rank (only fabric_config, mesh_id and host_rank may differ). The local-binding checks emit the TT_MESH_ID /
    // TT_MESH_HOST_RANK diagnostics that tt-run users and tests rely on, and run on every init path. The cross-rank
    // checks reuse the descriptors gathered in gather_fabric_config_descriptors() and are skipped when none were
    // gathered (single-host auto-discovery). Must run after the mesh graph is built and before the topology mapper,
    // routing tables or FabricContext use the binding.
    void validate_fabric_config_compatibility();

    // All-gather every rank's FabricSettings into gathered_fabric_configs_. Done once, up front in
    // init_control_plane, so both the per-mesh MeshGraph build and validate_fabric_config_compatibility() share one
    // collective instead of each issuing its own.
    void gather_fabric_config_descriptors();

    // Initialize fabric context if fabric is enabled
    void initialize_fabric_context();

    // Dependencies
    std::reference_wrapper<const ::tt::Cluster> cluster_;
    std::reference_wrapper<const ::tt::llrt::RunTimeOptions> rtoptions_;
    std::reference_wrapper<const ::tt::tt_metal::Hal> hal_;
    std::reference_wrapper<const tt_metal::distributed::multihost::DistributedContext> distributed_context_;

    // Fabric settings. Strict system health mode (reliability_mode) requires (expects) all links/devices to be
    // live: any downed devices/links result in an error. Otherwise the control plane is free to instantiate
    // fewer routing planes according to which links are available.
    tt_metal::FabricSettings config_;

    // Every rank's FabricSettings, gathered once in gather_fabric_config_descriptors(). Indexed by rank.
    // Used to build each mesh's config in MeshGraph and to cross-check compatibility, without a second all-gather.
    std::vector<tt_metal::FabricSettings> gathered_fabric_configs_;

    // TODO: remove this from local node control plane. Can get it from the global control plane
    std::unique_ptr<tt::tt_metal::PhysicalSystemDescriptor> physical_system_descriptor_;
    // The factory descriptor, filtered to this job's hosts. Null when none is configured. Declared before
    // the mapper because the mapper solves on it and so must not outlive it.
    std::unique_ptr<tt::tt_metal::PhysicalSystemDescriptor> fsd_physical_system_descriptor_;
    std::unique_ptr<tt::tt_fabric::TopologyMapper> topology_mapper_;
    std::unique_ptr<RoutingTableGenerator> routing_table_generator_;
    std::unique_ptr<FabricFlatAddressRoutingTableGenerator> fabric_flat_address_routing_table_generator_;
    std::unique_ptr<MeshGraph> mesh_graph_;
    // The live view re-discovered by refresh_connectivity_diff(). Held as a member because
    // link_health_ keeps a pointer to it between refreshes; physical_system_descriptor_ cannot be
    // replaced instead, since the topology mapper still references it.
    std::unique_ptr<tt_metal::PhysicalSystemDescriptor> refreshed_live_descriptor_;

    // Declared after everything it points into -- both descriptors and the mapper -- so it is destroyed
    // first. Null when no factory descriptor is configured.
    std::unique_ptr<experimental::LinkHealth> link_health_;
    std::vector<experimental::LinkInfo> locally_unhealthy_;

    std::map<FabricNodeId, ChipId> logical_mesh_chip_id_to_physical_chip_id_mapping_;

    // map[mesh_fabric_id][direction] has a vector of ethernet channels in that direction
    std::map<FabricNodeId, std::unordered_map<RoutingDirection, std::vector<chan_id_t>>>
        router_port_directions_to_physical_eth_chan_map_;

    // map[mesh_fabric_id][direction] has the number of live routing planes in that direction
    std::map<FabricNodeId, std::unordered_map<RoutingDirection, size_t>>
        router_port_directions_to_num_routing_planes_map_;

    // min over every host's router_port_directions_to_num_routing_planes_map_ N/S/E/W counts; 0 until computed, max if
    // no router has one
    size_t domain_routing_plane_count_ = 0;

    // map[mesh_fabric_id][direction] has the number of reserved routing planes in that direction
    std::map<FabricNodeId, std::unordered_map<RoutingDirection, size_t>>
        router_port_directions_to_num_reserved_planes_map_;

    // tables[mesh_fabric_id][eth_chan]
    std::map<FabricNodeId, std::vector<std::vector<chan_id_t>>>
        intra_mesh_routing_tables_;  // table that will be written to each ethernet core
    std::map<FabricNodeId, std::vector<std::vector<chan_id_t>>>
        inter_mesh_routing_tables_;  // table that will be written to each ethernet core
    // Fabric-over-NOC architectures: pre-built routing structs keyed by physical chip id.
    // Populated by configure_routing_tables_for_fabric_flat_address() during discovery phase.
    std::map<uint32_t, tt::tt_fabric::fabric_flat_address_routing_l1_info_t> fabric_flat_address_routing_tables_;
    // Store the logical direction assigned to each exit node (an exit node is fully specified by
    // a FabricNodeId and logical channel id)
    std::map<FabricNodeId, std::unordered_map<chan_id_t, RoutingDirection>> exit_node_directions_;
    // Unique exit FabricNodeIds on src mesh for each dst mesh (inter-mesh edges)
    std::unordered_map<MeshId, std::unordered_map<MeshId, std::unordered_set<FabricNodeId>>>
        intermesh_exit_fabric_node_ids_;
    // Directed inter-mesh links: exit node on src mesh paired with peer node on dst mesh (same cable / logical port).
    std::unordered_map<MeshId, std::unordered_map<MeshId, std::vector<std::pair<FabricNodeId, FabricNodeId>>>>
        intermesh_exit_peer_fabric_node_id_pairs_;

    // Per-channel inter-mesh peer map: my (FabricNode, physical_chan) -> (peer FabricNode, peer physical_chan).
    //
    // This is the AUTHORITATIVE per-cable answer to "what is at the other end of this
    // inter-mesh ethernet channel?" populated directly from PSD physical cable info during
    // port assignment. get_connected_mesh_chip_chan_ids consults this map first for inter-mesh
    // queries instead of relying on the chip-level inter_mesh_connectivity_ structure, which
    // collapses multiple distinct peer chips for the same (src_chip, dst_mesh) pair into a
    // single edge and only retains the first peer chip — silently corrupting per-channel
    // routing whenever a single src chip is cabled to more than one chip in a given dst mesh.
    std::map<FabricNodeId, std::unordered_map<chan_id_t, std::pair<FabricNodeId, chan_id_t>>> intermesh_chan_to_peer_;
    // Mapping from MeshId, MeshHostRankId to MPI rank
    std::unordered_map<MeshId, std::unordered_map<MeshHostRankId, tt_metal::distributed::multihost::Rank>> mpi_ranks_;
    std::unordered_map<tt_metal::distributed::multihost::Rank, std::pair<MeshId, MeshHostRankId>>
        global_logical_bindings_;

    // custom logic to order eth channels
    void order_ethernet_channels();

    routing_plane_id_t get_routing_plane_id(
        chan_id_t eth_chan_id, const std::vector<chan_id_t>& eth_chans_in_direction) const;

    // Tries to get a valid downstream channel from the candidate_target_chans
    // First along same routing plane, but if not available, take round robin from candidates
    chan_id_t get_downstream_eth_chan_id(
        chan_id_t src_routing_plane_id, const std::vector<chan_id_t>& candidate_target_chans) const;

    ChipId get_physical_chip_id_from_eth_coord(const EthCoord& eth_coord) const;

    void load_physical_chip_mapping(
        const std::map<FabricNodeId, ChipId>& logical_mesh_chip_id_to_physical_chip_id_mapping);

    // Load the configured factory system descriptor, restricted to this job's hosts, and fill
    // fsd_physical_system_descriptor_. No-op when none is configured.
    //
    // Every failure mode here is collective: the ranks agree on the host filter before any of them
    // ingests, so either all of them continue or all of them throw. A rank that gave up and mapped on live
    // instead would disagree with its peers about which cables exist, and any collective gated on that
    // deadlocks.
    void ingest_factory_system_descriptor();

    // A STRICT mesh graph may run with relaxed system health. A RELAXED mesh graph may not run with
    // STRICT system health.
    void validate_system_health_against_mesh_graph_policy() const;

    // The descriptor the mapper solves on: the factory one when there is one, else the live one. Solving
    // on the factory descriptor is the point of the feature -- it keeps a downed cable from changing where
    // the mesh lands.
    const tt::tt_metal::PhysicalSystemDescriptor& descriptor_to_map_on() const;

    // Joins between placed fabric nodes and physical_system_descriptor_, by address. The AsicID here is
    // that descriptor's own label: only ever pass it back to the descriptor, never compare it with a
    // UMD chip unique id.
    tt::tt_metal::AsicID get_descriptor_asic_id(const FabricNodeId& fabric_node_id) const;
    // Empty when the descriptor has no such ASIC or the mesh graph solve did not place it.
    std::optional<FabricNodeId> find_fabric_node_id_from_descriptor_asic_id(tt::tt_metal::AsicID asic_id) const;
    FabricNodeId get_fabric_node_id_from_descriptor_asic_id(tt::tt_metal::AsicID asic_id) const;

    // Build link_health_. Runs after intermesh connectivity, so intra-mesh directions and the mesh graph
    // are settled and every record can be given its logical view.
    void construct_link_health_after_intermesh();

    // Extras in live are fine -- the factory descriptor is golden about what must exist, not what may.
    // Too many missing cables is not: past a threshold the descriptor does not describe this machine.
    void check_fsd_compatibility_and_downed_fraction();

    // Cross-check the local half of the downed set against the cluster's own ethernet status. Never fatal
    // when a factory descriptor is set: the record is the result, not a reason to abort.
    void confirm_local_downed_links();

    // Move holes that sit on routing planes fabric already gave up on out of the active set. Must run
    // after the plane trim and the cross-host merge, so every rank classifies identically.
    void classify_unused_downed_after_plane_trim();

    // A used downed link fails when that mesh's intra policy is STRICT, or when intermesh is STRICT.
    void reject_used_downed_links_under_strict_policy();
    // Live routing planes in a given direction: the post-health-check active plane count.
    // Note: this includes reserved planes as well, as opposed to get_num_usable_routing_planes.
    size_t get_num_live_routing_planes(FabricNodeId fabric_node_id, RoutingDirection routing_direction) const;
    void initialize_dynamic_routing_plane_counts(
        const IntraMeshConnectivity& intra_mesh_connectivity,
        tt_fabric::FabricConfig fabric_config,
        tt_fabric::FabricReliabilityMode reliability_mode);
    void trim_ethernet_channels_not_mapped_to_live_routing_planes();
    // Collective: every host calls it once the live plane counts are final.
    void compute_domain_routing_plane_count();

    void validate_mesh_connections(MeshId mesh_id) const;
    void validate_mesh_connections() const;

    // Takes RoutingTableGenerator table and converts to routing tables for each ethernet port
    void convert_fabric_routing_table_to_chip_routing_table();

    using Routing2DActionVectors = std::array<std::uint8_t, Routing2DCodec::ACTION_VECTOR_CAPACITY_BYTES>;

    void write_routing_tables_for_fabric_flat_address_() const;
    void write_routing_tables_for_fabric_ethernet_() const;
    tt::tt_fabric::fabric_flat_address_routing_l1_info_t init_fabric_flat_address_routing_table_(
        const FabricNodeId& src_node) const;
    void write_routing_tables_to_eth_cores(MeshId mesh_id, ChipId chip_id) const;
    void write_routing_info_to_devices(
        MeshId mesh_id,
        ChipId chip_id,
        const MeshShape& mesh_shape,
        const RoutingTable& intra_mesh_routing_table,
        const RoutingTable& inter_mesh_routing_table,
        const Routing2DActionVectors* action_vectors_2d) const;
    WorkerConnectionTables compute_worker_connection_table(const FabricNodeId& fabric_node_id) const;
    // This host's chips of the user meshes, mesh by mesh: the routing pass and the connection table pass both use it
    std::vector<FabricNodeId> local_user_fabric_nodes(MeshId mesh_id) const;
    // Helper functions to compute and embed routing path tables
    void compute_and_embed_1d_routing_path_table(MeshId mesh_id, routing_l1_info_t& routing_info) const;
    Routing2DActionVectors compute_2d_routing_action_vectors(
        MeshId mesh_id, const MeshShape& mesh_shape, const RoutingTable& intra_mesh_routing_table) const;
    void compute_and_embed_2d_routing_path_table(
        MeshId mesh_id,
        ChipId chip_id,
        const MeshShape& mesh_shape,
        const Routing2DActionVectors& action_vectors,
        const RoutingTable& inter_mesh_routing_table,
        routing_l1_info_t& routing_info) const;

    // Helper to populate fabric connection info for both router and mux configurations
    void populate_fabric_connection_info(
        tt::tt_fabric::fabric_connection_info_t& worker_connection_info,
        tt::tt_fabric::fabric_connection_info_t& dispatcher_connection_info,
        tt::tt_fabric::fabric_connection_info_t& tensix_connection_info,
        const FabricNodeId& fabric_node_id,
        ChipId physical_chip_id,
        chan_id_t eth_channel_id) const;

    // UDM-specific helper to write per-worker connection info to each worker core's L1
    void write_udm_fabric_connections_to_tensix_cores(
        ChipId physical_chip_id,
        const tt::tt_fabric::tensix_fabric_connections_l1_info_t& fabric_mux_connections,
        const tt::tt_fabric::tensix_fabric_connections_l1_info_t& fabric_dispatcher_connections) const;

    void assign_direction_to_fabric_eth_chan(
        const FabricNodeId& fabric_node_id, chan_id_t chan_id, RoutingDirection direction);

    void assign_direction_to_fabric_eth_core(
        const FabricNodeId& fabric_node_id, const tt::tt_metal::CoreCoord& eth_core, RoutingDirection direction);

    // Top level function responsible for generating intermesh connectivity
    // based on the MGD and Physical State of the system.
    // This function will annotate physical connections between physical meshes (exit nodes)
    // with a logical direction and channel id.
    // This function requires the Physical System Descriptor and Intra-Mesh Connectivity in
    // the Mesh Graph to be initialized.
    // Once this function returns, Inter Mesh Connectivity will be specified in the Mesh Graph
    // and Routing Table Generator.
    void generate_intermesh_connectivity();

    // Rebuild the inter-mesh exit/peer maps (intermesh_exit_peer_fabric_node_id_pairs_ and
    // intermesh_exit_fabric_node_ids_) purely from the shared, broadcast-identical intermesh_connections.
    // See the definition for why this replaces the old per-rank push + cross-host merge (Finding A fix).
    void rebuild_intermesh_exit_maps_from_connections(const AnnotatedIntermeshConnections& intermesh_connections);

    // Gather physical inter-mesh cables toward one neighbor host (no port/direction assignment; that
    // is deferred to rank-0 pairing which sees both endpoints of every cable).
    std::vector<PortDescriptor> gather_intermesh_cables_for_exit_nodes(
        const std::string& my_host,
        const std::string& neighbor_host,
        bool strict_binding,
        const std::unordered_set<FabricNodeId>& requested_exit_nodes,
        uint32_t neighbor_mpi_rank);

    // Multi-Host Intermesh Connectivity Helper Function:
    // Build this mesh's PortDescriptorTable by gathering cables toward every requested neighbor mesh.
    // Physical facts only; rank-0 pairing assigns logical ports/directions later.
    PortDescriptorTable generate_port_descriptor_table();

    // Multi-Host Intermesh Connectivity Helper Function:
    // If the user has specified the logical devices to connect between meshes, this function will return
    // the FabricNodeIds of the requested logical exit nodes.
    std::unordered_set<FabricNodeId> get_requested_exit_nodes(
        MeshId my_mesh_id,
        MeshId neighbor_mesh_id,
        const RequestedIntermeshPorts& requested_intermesh_ports,
        const std::vector<FabricNodeId>& src_exit_nodes) const;

    // Multi-Host Intermesh Connectivity Helper Function:
    // Have each host send their port descriptors to the controller host, for intermesh connectivity generation.
    void forward_descriptors_to_controller(
        PortDescriptorTable& port_descriptors, uint32_t my_rank, const std::string& my_host);

    // Multi-Host Intermesh Connectivity Helper Function:
    // Have the controller host send the generated intermesh connections to each host.
    void forward_intermesh_connections_from_controller(AnnotatedIntermeshConnections& intermesh_connections);

    // Multi-Host Intermesh Connectivity Helper Function:
    // Runs on the controller host and pairs logical port descriptors to generate intermesh connections.
    // Pairing is based on the physical connections between exit nodes.
    AnnotatedIntermeshConnections pair_logical_intermesh_ports(const PortDescriptorTable& port_descriptors);

    // Multi-Host Intermesh Connectivity Helper Function:
    // Runs on all hosts: Given the local port descriptors, this function will return the full list of intermesh
    // connections.
    AnnotatedIntermeshConnections convert_port_descriptors_to_intermesh_connections(
        PortDescriptorTable& port_descriptors);

    // Single-Host Intermesh Connectivity Helper Function:
    // Generate intermesh connections for the local host.
    AnnotatedIntermeshConnections generate_intermesh_connections_on_local_host();

    // Validate the resolved inter-mesh pairing: per-mesh-pair counts against the MGD, plus the placement
    // invariants derivable from the (broadcast-identical) annotated intermesh_connections (direction rules).
    void validate_requested_intermesh_connections(const AnnotatedIntermeshConnections& intermesh_connections) const;

    std::unique_ptr<FabricContext> fabric_context_;

    // Distributed contexts for each multi-host mesh, that this host is part of - this is typically a single mesh.
    std::unordered_map<MeshId, std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext>>
        distributed_contexts_;

    std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext> host_local_context_;

    // This method performs validation through assertions and exceptions.
    void validate_torus_setup(tt::tt_fabric::FabricConfig fabric_config) const;
    std::string get_galaxy_cabling_descriptor_path(tt::tt_fabric::FabricConfig fabric_config) const;
};

}  // namespace tt::tt_fabric
