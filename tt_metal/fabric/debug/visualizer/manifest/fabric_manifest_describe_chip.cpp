// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe_chip.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <utility>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
#include "tt_metal/fabric/fabric_builder.hpp"
#include "tt_metal/fabric/fabric_router_builder.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::manifest {

namespace {

// Describes the chip's local sync: how many routers take part, on which channels, and the router on `master_eth_chan`
// (KernelCreationContext::master_router_chan) that leads it.
LocalSync describe_local_sync(
    const std::vector<Router>& routers,
    FabricNodeId node,
    uint32_t num_routers,
    uint32_t router_channels_mask,
    uint32_t master_eth_chan) {
    const auto master =
        std::ranges::find(routers, master_eth_chan, [](const Router& router) { return router.placement.eth_chan; });
    TT_FATAL(
        master != routers.end(),
        "Fabric manifest: {}'s local sync master is channel {}, which has no router",
        node,
        master_eth_chan);
    return LocalSync{
        .master = RouterRef{.node = node, .key = master->key.value},
        .num_routers = num_routers,
        .router_channels_mask = router_channels_mask,
    };
}

// Fails when two of the chip's routers have the same key: describe_router keys each router by the direction it faces
// and its routing plane, which ControlPlane gives each channel once.
void check_router_keys_unique(const std::vector<Router>& routers, FabricNodeId node) {
    std::set<std::string> keys;
    for (const auto& router : routers) {
        const std::string key = router_key(router.key.value);
        TT_FATAL(keys.insert(key).second, "Fabric manifest: {} has two routers keyed {}", node, key);
    }
}

}  // namespace

void set_producer_from_edge(std::vector<Router>& routers, const RouterRef& source, const DownstreamEdge& edge) {
    // The tensix mux, not the sender channel, takes the traffic of an edge that ends at it
    if (edge.through_tensix_mux) {
        return;
    }

    // Get the target router of the downstream edge
    const SenderChannelRef& landing = edge.downstream_channel;
    const auto target =
        std::ranges::find(routers, landing.router.key, [](const Router& router) { return router.key.value; });

    // Set the producer of the landing channel to the source router
    TT_FATAL(
        landing.router.node == source.node && target != routers.end(),
        "Fabric manifest: {}'s edge{} lands on {}, which is not a router on its chip",
        router_path(source),
        edge.number.value,
        sender_channel_path(landing));
    auto& senders = target->channels.senders;
    TT_FATAL(
        landing.vc < senders.size() && landing.channel < senders[landing.vc].size(),
        "Fabric manifest: {}'s edge{} lands on {}, a sender channel its router doesn't have",
        router_path(source),
        edge.number.value,
        sender_channel_path(landing));
    auto& producer = senders[landing.vc][landing.channel].producer;
    TT_FATAL(
        !producer.has_value(),
        "Fabric manifest: {}'s edge{} lands on {}, which already has a producer",
        router_path(source),
        edge.number.value,
        sender_channel_path(landing));
    producer = SiblingRouter{.router = source};
}

void describe_sibling_producers(std::vector<Router>& routers, FabricNodeId node) {
    for (const auto& router : routers) {
        const RouterRef source{.node = node, .key = router.key.value};
        // `intra_chip_downstream_edges` contains a list per active vc, so edges is the list
        // for one particular vc
        for (const auto& edges : router.intra_chip_downstream_edges) {
            for (const auto& edge : edges) {
                set_producer_from_edge(routers, source, edge);
            }
        }
    }
}

LocalChip describe_local_chip(const FabricBuilder& fabric_builder, const FabricManifestContext& manifest_context) {
    const FabricNodeId node = fabric_builder.get_local_fabric_node_id();
    const ChipRoutingFacts& chip_facts = fabric_builder.get_chip_facts();

    // Describe the chip's routers, in Ethernet channel order
    KeyedList<Router> routers;
    routers.reserve(fabric_builder.get_routers().size());
    for (const auto& [eth_chan, router_builder] : fabric_builder.get_routers()) {
        routers.push_back(router_builder->describe_for_manifest(chip_facts, manifest_context));
    }
    std::ranges::sort(routers, {}, [](const Router& router) { return router.placement.eth_chan; });

    // Ensure the routers have unique keys as they should correspond to a unique router per channel
    check_router_keys_unique(routers, node);
    // Set each sender channel a sibling feeds from the sibling's downstream edge
    describe_sibling_producers(routers, node);

    const KernelCreationContext kernel_context = fabric_builder.kernel_creation_context();
    LocalSync local_sync = describe_local_sync(
        routers,
        node,
        static_cast<uint32_t>(kernel_context.num_local_fabric_routers),
        kernel_context.router_channels_mask,
        kernel_context.master_router_chan);
    return LocalChip{
        .z_port_role = z_role_of(chip_facts.per_direction_capabilities),
        .local_sync = std::move(local_sync),
        .routers = std::move(routers),
    };
}

void PublishedChips::publish(ChipId physical_chip_id, LocalChip chip, uint32_t num_initialized_routers) {
    TT_FATAL(
        physical_chip_id >= 0 && static_cast<size_t>(physical_chip_id) < chips_by_physical_id_.size(),
        "Fabric manifest: chip {} is past the {} chips the builder context holds",
        physical_chip_id,
        chips_by_physical_id_.size());
    auto& slot = chips_by_physical_id_[physical_chip_id];
    TT_FATAL(!slot.has_value(), "Fabric manifest: chip {} was already published", physical_chip_id);
    TT_FATAL(
        chip.routers.size() == num_initialized_routers,
        "Fabric manifest: chip {} published {} routers, but the builder initialized {}",
        physical_chip_id,
        chip.routers.size(),
        num_initialized_routers);
    slot = std::move(chip);
}

bool PublishedChips::has(ChipId physical_chip_id) const {
    return physical_chip_id >= 0 && static_cast<size_t>(physical_chip_id) < chips_by_physical_id_.size() &&
           chips_by_physical_id_[physical_chip_id].has_value();
}

const LocalChip& PublishedChips::get(ChipId physical_chip_id) const {
    TT_FATAL(has(physical_chip_id), "Fabric manifest: chip {} was not published", physical_chip_id);
    return *chips_by_physical_id_[physical_chip_id];
}

}  // namespace tt::tt_fabric::manifest
