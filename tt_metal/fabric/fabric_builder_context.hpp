// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <internal/fabric/inter_domain.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>  // ChipId
#include "erisc_datamover_builder.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/builder/router_channel_layouts.hpp"
#include "tt_metal/fabric/fabric_tensix_builder.hpp"
#include "tt_metal/fabric/channel_trimming_import.hpp"
#include <vector>
#include <memory>
#include <array>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>

namespace tt::tt_fabric {

namespace manifest {
class PublishedChips;
}  // namespace manifest

class FabricContext;

/**
 * IntermeshVCMode - Defines intermesh VC requirements
 */
enum class IntermeshVCMode : uint8_t {
    DISABLED,                    // No intermesh VC (single mesh or no intermesh connectivity)
    EDGE_ONLY,                   // Intermesh VC on edge nodes only (traffic sinks at mesh boundary)
    FULL_MESH,                   // Intermesh VC throughout mesh (traffic can traverse nodes within mesh)
    FULL_MESH_WITH_PASS_THROUGH  // Intermesh VC with inter-mesh pass-through (e.g., A→B→C routing)
};

/**
 * IntermeshVCConfig - System-level intermesh VC configuration
 *
 * Determined during FabricContext initialization based on:
 * - Number of meshes in MeshGraph
 * - Intermesh connectivity topology
 * - Whether traffic traverses within meshes or passes through intermediate meshes
 *
 * Modes:
 * - DISABLED: No intermesh connectivity
 * - EDGE_ONLY: VC1 on edge nodes only, traffic sinks at mesh boundary
 * - FULL_MESH: VC1 throughout mesh, traffic can traverse nodes within target mesh
 * - FULL_MESH_WITH_PASS_THROUGH: VC1 with inter-mesh routing (A→B→C)
 */
struct IntermeshVCConfig {
    IntermeshVCMode mode = IntermeshVCMode::DISABLED;
    bool requires_vc1 = false;                    // True if VC1 needed for intermesh
    bool requires_vc1_full_mesh = false;          // True if VC1 needed throughout mesh (not just edges)
    bool requires_vc1_mesh_pass_through = false;  // True if VC1 must support inter-mesh pass-through
    bool requires_vc2 = false;                    // True if VC2 needed (Blackhole + 2D + no UDM/mux)
    bool requires_host_rdma = false;              // TT_METAL_ENABLE_FABRIC_HOST_RDMA=1 to enable
    bool vc2_forwards = false;
    // TT_METAL_FABRIC_DISABLE_INTERMESH_VC=1: inter-mesh traffic lands on VC0 and goes only N or S from the
    // landing chip. Deadlock-free only for traffic that cannot form a buffer cycle across meshes.
    bool intermesh_vc_disabled = false;

    static IntermeshVCConfig disabled() { return IntermeshVCConfig(); }

    static IntermeshVCConfig edge_only() {
        IntermeshVCConfig config;
        config.mode = IntermeshVCMode::EDGE_ONLY;
        config.requires_vc1 = true;
        return config;
    }

    static IntermeshVCConfig full_mesh() {
        IntermeshVCConfig config;
        config.mode = IntermeshVCMode::FULL_MESH;
        config.requires_vc1 = true;
        config.requires_vc1_full_mesh = true;
        return config;
    }

    static IntermeshVCConfig full_mesh_with_pass_through() {
        IntermeshVCConfig config;
        config.mode = IntermeshVCMode::FULL_MESH_WITH_PASS_THROUGH;
        config.requires_vc1 = true;
        config.requires_vc1_full_mesh = true;
        config.requires_vc1_mesh_pass_through = true;
        return config;
    }

    // Per-router VC1 mode predicates. These are pure functions of this (system-global) config and
    // the router's own inter/intra-mesh placement — evaluate per router, do not cache.
    //
    // VC1 is actively serviced (VC1 sender+receiver steps run) when:
    //  - intra-mesh router with full-mesh VC1, or
    //  - inter-mesh router with pass-through VC1
    bool vc1_serviced_for(bool is_inter_mesh) const {
        return (!is_inter_mesh && requires_vc1_full_mesh) || (is_inter_mesh && requires_vc1_mesh_pass_through);
    }

    // Inter-mesh full-mesh routers cross incoming VC0 link traffic over to the VC1 downstream
    // interface array (their own VC1 steps are compiled out — see vc1_serviced_for).
    bool vc0_crossover_to_vc1_for(bool is_inter_mesh) const { return is_inter_mesh && requires_vc1_full_mesh; }
};

// True when some pair of meshes is more than one inter-mesh hop apart. A direct neighbor is one hop, so
// traffic between those two meshes does not cross a third. Edges are treated as undirected.
bool intermesh_graph_exceeds_one_hop(const InterMeshConnectivity& connectivity);

/**
 * FabricBuilderContext
 *
 * Build-time state and config selection for fabric initialization.
 * Owned by FabricContext (lazy initialized on first access).
 *
 * Responsibilities:
 * - Pre-built EDM config templates
 * - Per-device build state (master router channels, initialized router counts)
 * - Tensix config (lazy init after routing tables configured)
 * - Config selection via get_fabric_router_config()
 * - Router address information
 */
class FabricBuilderContext {
public:
    explicit FabricBuilderContext(const FabricContext& fabric_context);
    ~FabricBuilderContext();

    // Non-copyable, non-movable (owned by FabricContext)
    FabricBuilderContext(const FabricBuilderContext&) = delete;
    FabricBuilderContext& operator=(const FabricBuilderContext&) = delete;
    FabricBuilderContext(FabricBuilderContext&&) = delete;
    FabricBuilderContext& operator=(FabricBuilderContext&&) = delete;

    // ============ Access to Parent Context ============
    const FabricContext& get_fabric_context() const { return fabric_context_; }

    // ============ Config Selection ============
    // Returns the appropriate EDM config based on tensix config and direction
    FabricEriscDatamoverConfig& get_fabric_router_config(
        FabricTensixConfig fabric_tensix_config = FabricTensixConfig::DISABLED,
        eth_chan_directions direction = eth_chan_directions::EAST) const;

    // ============ Max Channel Counts ============
    const std::array<std::size_t, builder_config::MAX_NUM_VCS>& get_max_sender_channels_per_vc() const {
        return max_sender_channels_per_vc_;
    }
    const std::array<std::size_t, builder_config::MAX_NUM_VCS>& get_max_receiver_channels_per_vc() const {
        return max_receiver_channels_per_vc_;
    }

    // ============ Stream-Register Assignment ============
    // The fabric's (mesh's) shared stream-register assignment, derived once from the fabric's
    // family maxima and the mesh's credit plan. Every builder reads this one object, so the
    // flat-channel -> register-id map is identical on every router in the mesh by construction --
    // the kernel resolves a downstream router's register through its own table, and that lookup is
    // only correct if the maps agree.
    const StreamAssignment& get_stream_assignment(MeshId mesh_id) const;
    CreditTransportPlan get_credit_transport_plan() const;

    // ============ Tensix Config ============
    // Call after routing tables are configured. No-op unless fabric tensix is enabled.
    void initialize_tensix_config(const FabricTensixSessionInputs& inputs);
    FabricTensixDatamoverConfig& get_tensix_config() const;
    bool has_tensix_config() const { return tensix_config_ != nullptr; }

    // ============ Per-Device Build State ============
    void set_num_fabric_initialized_routers(ChipId chip_id, size_t num_routers);
    uint32_t get_num_fabric_initialized_routers(ChipId chip_id) const;

    void set_fabric_master_router_chan(ChipId chip_id, chan_id_t chan_id);
    chan_id_t get_fabric_master_router_chan(ChipId chip_id) const;

    // ============ Fabric Manifest ============
    // Each local chip's finished manifest chip, which its FabricBuilder publishes at build time and the manifest reads
    // at write time. The builder publishes through the non-const getter, and the manifest reads through the const one.
    manifest::PublishedChips& get_manifest_chips();
    const manifest::PublishedChips& get_manifest_chips() const;

    // ============ Router Address Info ============
    std::vector<size_t> get_fabric_router_addresses_to_clear() const;
    std::pair<uint32_t, uint32_t> get_fabric_router_sync_address_and_status() const;
    std::optional<std::pair<uint32_t, EDMStatus>> get_fabric_router_ready_address_and_signal() const;
    std::pair<uint32_t, uint32_t> get_fabric_router_termination_address_and_signal() const;

    // ============ Router Channel Layouts ============
    // See RouterChannelLayouts.
    void clear_router_channel_layouts() { router_channel_layouts_.begin_launch(); }
    void publish_router_channel_layout(FabricNodeId node, chan_id_t eth_chan, const RouterChannelLayout& layout) {
        router_channel_layouts_.publish(node, eth_chan, layout);
    }
    void exchange_router_channel_layouts(
        const tt::tt_metal::distributed::multihost::DistributedContext& context,
        RouterChannelLayouts::LaunchHeader header,
        const RouterChannelLayouts::HeaderCheck& check) {
        router_channel_layouts_.exchange(context, header, check);
        router_channel_layouts_.check_links(context);
    }
    const RouterChannelLayout& get_router_channel_layout(FabricNodeId node, chan_id_t eth_chan) const {
        return router_channel_layouts_.get(node, eth_chan);
    }
    const RouterChannelLayout* find_router_channel_layout(FabricNodeId node, chan_id_t eth_chan) const {
        return router_channel_layouts_.find(node, eth_chan);
    }
    PeerLayout get_peer_router_channel_layout(FabricNodeId node, chan_id_t eth_chan) const {
        return router_channel_layouts_.peer(node, eth_chan);
    }

    // ============ Inter-domain ============
    void set_inter_domain_ports(std::vector<internal::InterDomainPort> ports) {
        inter_domain_ports_ = std::move(ports);
    }
    const std::vector<internal::InterDomainPort>& get_inter_domain_ports() const { return inter_domain_ports_; }

    // ============ Diagnostic Buffer Map ============
    /** Returns the diagnostic buffer locations for all routers.
     *  The layout is identical across all router cores in the fabric. */
    FabricRouterDiagnosticBufferMap get_telemetry_and_metadata_buffer_map() const {
        TT_FATAL(router_config_ != nullptr, "Error, fabric router config is uninitialized");
        return router_config_->get_telemetry_and_metadata_buffer_map();
    }

    // ============ Channel Trimming Overrides ============
    const std::optional<ChannelTrimmingOverrideMap>& get_channel_trimming_overrides() const {
        return channel_trimming_overrides_;
    }
    const ChannelTrimmingGlobalOverrides& get_channel_trimming_global_overrides() const {
        return channel_trimming_global_overrides_;
    }
    // Where each router sizes its own channels: the owned routers' rows (absent without a profile or an override), and
    // for a capture, their senders. The fabric graph sets both.
    void set_router_trimming_rows(RouterTrimmingRows rows) { router_trimming_rows_ = std::move(rows); }
    const RouterTrimmingRow* find_router_trimming_row(ChipId chip, chan_id_t eth_chan) const {
        const auto it = router_trimming_rows_.find(make_override_key(chip, eth_chan));
        return it == router_trimming_rows_.end() ? nullptr : &it->second;
    }
    void set_captured_routers(CapturedRouterMap routers) { captured_routers_ = std::move(routers); }
    const CapturedRouterMap& get_captured_routers() const { return captured_routers_; }

    // ============ Intermesh VC Configuration ============
    const IntermeshVCConfig& get_intermesh_vc_config() const { return intermesh_vc_config_; }
    bool requires_intermesh_vc() const { return intermesh_vc_config_.requires_vc1; }
    bool requires_intermesh_vc_full_mesh() const { return intermesh_vc_config_.requires_vc1_full_mesh; }
    bool requires_intermesh_vc_mesh_pass_through() const { return intermesh_vc_config_.requires_vc1_mesh_pass_through; }
    bool requires_vc2() const { return intermesh_vc_config_.requires_vc2; }
    bool requires_host_rdma() const { return intermesh_vc_config_.requires_host_rdma; }

private:
    IntermeshVCConfig compute_intermesh_vc_config() const;
    StreamAssignment compute_stream_assignment(MeshId mesh_id) const;

    friend class FabricContext;

    const FabricContext& fabric_context_;

    // Channel trimming overrides loaded from profile YAML (if specified)
    std::optional<ChannelTrimmingOverrideMap> channel_trimming_overrides_;

    // Global channel trimming overrides loaded from override YAML (if specified)
    ChannelTrimmingGlobalOverrides channel_trimming_global_overrides_;
    RouterTrimmingRows router_trimming_rows_;
    CapturedRouterMap captured_routers_;

    IntermeshVCConfig intermesh_vc_config_;

    // Computed max channel counts based on actual router types in this fabric
    std::array<std::size_t, builder_config::MAX_NUM_VCS> max_sender_channels_per_vc_{};
    std::array<std::size_t, builder_config::MAX_NUM_VCS> max_receiver_channels_per_vc_{};

    // The stream-register assignment, one per mesh (the credit plan follows express enablement,
    // which is per mesh). Filled for every local mesh during construction, then only read: the
    // builders that query it run concurrently, one thread per device, so populating it on demand
    // would race on this map.
    std::unordered_map<MeshId, StreamAssignment> stream_assignments_;

    // Pre-built EDM config templates
    std::unique_ptr<FabricEriscDatamoverConfig> router_config_;
    // Router config with mux extension for each direction (E, W, N, S)
    std::array<std::unique_ptr<FabricEriscDatamoverConfig>, eth_chan_directions::COUNT> router_with_mux_config_;

    // Tensix config (lazy init after routing tables configured)
    std::unique_ptr<FabricTensixDatamoverConfig> tensix_config_;

    // Per-device state
    size_t num_devices_ = 0;
    static constexpr chan_id_t UNINITIALIZED_MASTER_ROUTER_CHAN = std::numeric_limits<chan_id_t>::max();
    static constexpr uint32_t UNINITIALIZED_ROUTERS = std::numeric_limits<uint32_t>::max();
    std::vector<chan_id_t> master_router_chans_;
    std::vector<uint32_t> num_initialized_routers_;
    std::unique_ptr<manifest::PublishedChips> manifest_chips_;

    RouterChannelLayouts router_channel_layouts_;

    std::vector<internal::InterDomainPort> inter_domain_ports_;

    // Helper to create EDM config with given options
    std::unique_ptr<FabricEriscDatamoverConfig> create_edm_config(
        FabricTensixConfig fabric_tensix_config = FabricTensixConfig::DISABLED,
        eth_chan_directions direction = eth_chan_directions::EAST) const;

    // Helper to compute max channel counts for this fabric instance
    void compute_max_channel_counts();
};

}  // namespace tt::tt_fabric
