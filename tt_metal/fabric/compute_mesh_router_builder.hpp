// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include "tt_metal/fabric/fabric_router_builder.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/builder/protected_domain_effect.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"
#include "tt_metal/fabric/builder/connection_registry.hpp"

namespace tt::tt_fabric {

// Forward declarations
class ControlPlane;

/**
 * ComputeMeshRouterBuilder
 *
 * Implementation of FabricRouterBuilder for compute mesh routers.
 * Wraps FabricEriscDatamoverBuilder. This wrapper acts as the external interface for
 * router connections, translating between logical channels (VC + sender/receiver indices)
 * and internal builder channels.
 */
class ComputeMeshRouterBuilder : public FabricRouterBuilder {
public:
    /**
     * Build a ComputeMeshRouterBuilder with all necessary components.
     * Handles its own config lookup based on location and fabric context.
     *
     * @param fabric_context The fabric context; must outlive the returned builder
     * @param dispatch_core_type Core type the device's dispatch runs on
     * @param device The device to build on
     * @param program The fabric program
     * @param local_node The local fabric node ID
     * @param location Router location (eth_chan, remote_node, direction, is_dispatch)
     * @param chip_facts The chip's routing facts (edge capabilities, ring predicates), bound at chip scope
     * @param connection_registry Optional registry to record connections for testing
     * @param archetype Optional shape and turns to use instead of deriving them (for plugin builders)
     * @return A unique_ptr to the constructed ComputeMeshRouterBuilder
     */
    static std::unique_ptr<ComputeMeshRouterBuilder> build(
        const FabricContext& fabric_context,
        CoreType dispatch_core_type,
        tt::tt_metal::IDevice* device,
        tt::tt_metal::Program& program,
        FabricNodeId local_node,
        const RouterLocation& location,
        const ChipRoutingFacts& chip_facts,
        std::shared_ptr<ConnectionRegistry> connection_registry = nullptr,
        std::optional<RouterArchetype> archetype = std::nullopt,
        std::optional<RouterGraphInputs> graph_inputs = std::nullopt);

    // ============ FabricRouterBuilder Interface Implementation ============

    void configure_connection(
        FabricRouterBuilder& peer, uint32_t link_idx, uint32_t num_links, Topology topology, bool is_galaxy) override;

    void configure_for_dispatch() override;

    MasterRouterCandidate describe_master_router_candidate() const override;

    void create_kernel(tt::tt_metal::Program& program, const KernelCreationContext& ctx) override;

    std::optional<RouterChannelLayout> get_channel_layout() const override;

    // ============ Compute-Mesh Specific Methods ============

    /**
     * Build connection to fabric channel (for sender channels)
     *
     * @param vc Virtual channel ID
     * @param sender_channel_idx Logical sender channel index within the VC
     * @return SenderWorkerAdapterSpec for external connections
     */
    SenderWorkerAdapterSpec build_connection_to_fabric_channel(uint32_t vc, uint32_t sender_channel_idx);

    /**
     * Connect this router's receiver on `vc` to `downstream`'s sender channel (`vc`, `channel`).
     * The single connection the turn-set wiring makes per target; public so a plugin builder can
     * wire routers itself.
     */
    void connect_to_downstream_channel(ComputeMeshRouterBuilder& downstream, uint32_t vc, uint32_t channel);

    /**
     * This inter-domain router's link is down: relay everything it sends into `target`'s VC0 sender
     * channel `channel` (a same-side router on another plane) over the NoC.
     */
    void connect_inter_domain_relay(ComputeMeshRouterBuilder& target, uint32_t channel, bool split = false);

    /**
     * This inter-domain router's VC2 receiver also lands traffic on its scatter partner's plane: connect it to
     * `downstream`'s VC2 sender channel `channel` (a router on the partner plane), as its scatter bank.
     */
    void connect_inter_domain_scatter(ComputeMeshRouterBuilder& downstream, uint32_t channel);

    /**
     * This inter-domain router is an aux router (scenario 4): its VC2 receiver hands everything it takes to `owner`'s
     * receive relay (a same-side router owning a plane), which lands and forwards it on that plane.
     */
    void connect_inter_domain_receive_relay(ComputeMeshRouterBuilder& owner);

    /**
     * Settings two routers on one chip share for their link pairing: the NoC VC both use, and the
     * core placement for link `link_idx` of `num_links`.
     */
    void apply_link_settings(
        ComputeMeshRouterBuilder& peer,
        uint32_t noc_vc,
        uint32_t link_idx,
        uint32_t num_links,
        Topology topology,
        bool is_galaxy);

    uint32_t get_downstream_sender_channel(
        bool is_2D_routing, eth_chan_directions downstream_direction, uint32_t vc) const;

    eth_chan_directions get_eth_direction() const;
    size_t get_noc_x() const;
    size_t get_noc_y() const;
    size_t get_configured_risc_count() const;

    /**
     * Get the builder for a specific VC/channel combination
     * Encapsulates channel mapping + builder resolution
     *
     * @param vc Virtual channel index
     * @param channel Sender channel index within the VC
     * @return Pointer to the builder that owns the channel
     */
    FabricEriscDatamoverBuilder* get_builder_for_vc_channel(uint32_t vc, uint32_t channel) const;

    // ============ Compute-Mesh Specific Accessors ============

    FabricEriscDatamoverBuilder& get_erisc_builder() { return *erisc_builder_; }
    const FabricEriscDatamoverBuilder& get_erisc_builder() const { return *erisc_builder_; }

private:
    // Private constructor - use build() factory method
    ComputeMeshRouterBuilder(
        const FabricContext& fabric_context,
        FabricNodeId local_node,
        const RouterLocation& location,
        std::unique_ptr<FabricEriscDatamoverBuilder> erisc_builder,
        RouterVcShape vc_shape,
        RouterTurnSet turns_by_vc,
        std::shared_ptr<ConnectionRegistry> connection_registry);

    /**
     * Generic helper to establish connections from this router to a downstream router.
     * Iterates through all VCs and sender channels, establishing every direction-matching target.
     *
     * @param downstream_router The target router to connect to
     */
    void establish_connections_to_router(ComputeMeshRouterBuilder& downstream_router);

    // Compute-mesh specific state
    std::unique_ptr<FabricEriscDatamoverBuilder> erisc_builder_;
    RouterVcShape vc_shape_;
    RouterTurnSet turns_by_vc_;
    std::shared_ptr<ConnectionRegistry> connection_registry_;
    bool is_inter_mesh_;  // True if this router connects different meshes
};

}  // namespace tt::tt_fabric
