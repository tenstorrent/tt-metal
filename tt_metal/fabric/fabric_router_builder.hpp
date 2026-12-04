// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include <tt-metalium/workload/legacy/kernel_types.hpp>                // DataMovementProcessor, KernelBuildOptLevel
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>              // RoutingDirection
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>        // Topology
#include <hostdevcommon/fabric_common.h>                               // chan_id_t
#include "tt_metal/fabric/builder/fabric_master_router_selection.hpp"  // MasterRouterCandidate
#include "tt_metal/fabric/builder/protected_domain_effect.hpp"         // ChipRoutingFacts
#include "tt_metal/fabric/builder/router_channel_layouts.hpp"
#include <tt-umd/types/core_coordinates.hpp>  // CoreType

namespace tt::tt_metal {
class IDevice;
class Program;
}  // namespace tt::tt_metal

namespace tt::tt_fabric {

class FabricContext;
class ConnectionRegistry;

namespace manifest {
struct FabricManifestContext;
struct Router;
}  // namespace manifest

// ============ Router Location ============

/**
 * RouterLocation
 *
 * Minimal per-router topological info - "where is this router?"
 * Common state (device, program, local_node) is cached at FabricBuilder level.
 * Use aggregate initialization directly.
 */
struct RouterLocation {
    chan_id_t eth_chan;
    FabricNodeId remote_node;
    RoutingDirection direction;  // Use RoutingDirection, convert to eth_chan_directions when needed
    bool is_dispatch_link;
};

// ============ Kernel Creation Context ============

/**
 * KernelCreationContext
 *
 * Cluster-wide coordination info needed for kernel creation.
 * Computed by FabricBuilder (which sees all routers), passed to each router.
 */
struct KernelCreationContext {
    bool is_2D_routing;
    chan_id_t master_router_chan;
    size_t num_local_fabric_routers;
    uint32_t router_channels_mask;
};

/**
 * What inputs an ERISC's router kernel was created with.
 */
struct KernelInputs {
    tt::tt_metal::DataMovementProcessor processor;
    tt::tt_metal::NOC noc;
    // The level the kernel is compiled and linked at (EthernetConfig::opt_level).
    tt::tt_metal::KernelBuildOptLevel opt_level;
    std::vector<uint32_t> compile_args;
    std::unordered_map<std::string, uint32_t> named_compile_args;
    std::map<std::string, std::string> defines;
    std::vector<uint32_t> runtime_args;
};

// ============ Router Builder Abstract Base Class ============

/**
 * FabricRouterBuilder - Abstract base class for fabric router builders
 *
 * This base class provides:
 * - Common state shared by all router types (local node, location info)
 * - Non-virtual getters for common properties
 * - Pure virtual methods for derived-specific behavior
 *
 * Implementations:
 * - ComputeMeshRouterBuilder: For compute mesh routers (with tensix support)
 * - SwitchMeshRouterBuilder: For switch mesh routers (future, routing-only)
 *
 * Usage:
 *   auto router =
 *       FabricRouterBuilder::create(fabric_context, dispatch_core_type, device, program, local_node, location);
 *   router->configure_connection(*other_router, link_idx, num_links, topology, is_galaxy);
 */
class FabricRouterBuilder {
public:
    virtual ~FabricRouterBuilder() = default;

    /**
     * Factory method to create the appropriate router builder.
     * Determines router type (compute mesh vs switch mesh) internally based on fabric context.
     *
     * @param fabric_context The fabric context; must outlive the returned builder
     * @param dispatch_core_type Core type the device's dispatch runs on
     * @param device The device to build on
     * @param program The fabric program
     * @param local_node The local fabric node ID
     * @param location Router location (eth_chan, remote_node, direction, is_dispatch)
     * @param chip_facts The chip's routing facts (edge capabilities, ring predicates), bound at chip scope
     * @param connection_registry Records each connection the router makes, or null to record none
     * @return A unique_ptr to the appropriate FabricRouterBuilder implementation
     */
    static std::unique_ptr<FabricRouterBuilder> create(
        const FabricContext& fabric_context,
        CoreType dispatch_core_type,
        tt::tt_metal::IDevice* device,
        tt::tt_metal::Program& program,
        FabricNodeId local_node,
        const RouterLocation& location,
        const ChipRoutingFacts& chip_facts,
        std::shared_ptr<ConnectionRegistry> connection_registry = nullptr);

    // ============ Connection Methods ============

    /**
     * Configure connection between this router and a peer router.
     * Handles bidirectional VC connections, NOC VC configuration, and core placement optimizations.
     *
     * @param peer The peer router builder
     * @param link_idx The link index within the direction
     * @param num_links Total number of links in this direction
     * @param topology The fabric topology
     * @param is_galaxy Whether this is a galaxy cluster
     */
    virtual void configure_connection(
        FabricRouterBuilder& peer, uint32_t link_idx, uint32_t num_links, Topology topology, bool is_galaxy) = 0;

    /**
     * Configure this router for dispatch link operation.
     * Dispatch links require specific settings (e.g., higher context switching frequency).
     * Each router type decides how (or if) to configure for dispatch.
     */
    virtual void configure_for_dispatch() = 0;

    // ============ Common Property Getters (non-virtual) ============

    FabricNodeId get_local_fabric_node_id() const { return local_node_; }
    FabricNodeId get_peer_fabric_node_id() const { return location_.remote_node; }
    chan_id_t get_eth_channel() const { return location_.eth_chan; }
    RoutingDirection get_routing_direction() const { return location_.direction; }
    bool is_dispatch_link() const { return location_.is_dispatch_link; }
    const RouterLocation& get_location() const { return location_; }

    /**
     * What the choice of the chip's local handshake master needs to know about this router.
     * Call only after connect_routers(): it reads the router's final downstream connections.
     */
    virtual MasterRouterCandidate describe_master_router_candidate() const = 0;

    // ============ Build Methods ============

    /**
     * Compile any ancillary kernels this router needs (e.g., tensix mux).
     * Each router type decides what ancillary kernels it requires.
     *
     * @param program The program to compile kernels into
     */
    virtual void compile_ancillary_kernels(tt::tt_metal::Program& program) = 0;

    /**
     * Create the main router kernel for this router.
     * Each router type controls its own kernel source, compile args, runtime args, etc.
     *
     * @param program The program to create the kernel in
     * @param ctx Cluster-wide coordination info (master router, channel mask, etc.)
     */
    virtual void create_kernel(tt::tt_metal::Program& program, const KernelCreationContext& ctx) = 0;

    /**
     * This router's channel buffers, which its link peer and the routers feeding it need before their kernels are
     * created. A router type with no fabric channel buffers returns nothing; a router whose link peer is a fabric
     * router must return its layout, since the peer's compile time args read it.
     */
    virtual std::optional<RouterChannelLayout> get_channel_layout() const { return std::nullopt; }

    /**
     * Describe this router for the manifest, whole, before the builder is destroyed.
     * Call only after create_kernel(), when connection wiring and per-RISC compile-time arguments are final.
     */
    virtual manifest::Router describe_for_manifest(
        const ChipRoutingFacts& chip_facts, const manifest::FabricManifestContext& manifest_context) const = 0;

protected:
    // Protected constructor - only derived classes can construct
    FabricRouterBuilder(const FabricContext& fabric_context, FabricNodeId local_node, const RouterLocation& location) :
        fabric_context_(fabric_context), local_node_(local_node), location_(location) {}

    // Common state shared by all router types
    const FabricContext& fabric_context_;
    FabricNodeId local_node_;  // Same for all routers on a device
    RouterLocation location_;  // Per-router topological info (eth_chan, remote_node, direction, is_dispatch)
};

}  // namespace tt::tt_fabric
