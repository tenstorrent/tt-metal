// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric {
class FabricBuilder;
}  // namespace tt::tt_fabric

// The build-time describe functions for a local chip: describe_local_chip and what it needs all of the chip's routers
// for.

namespace tt::tt_fabric::manifest {

// Describes the local part of `fabric_builder`'s chip, whole: each router by its builder's describe_for_manifest, in
// Ethernet channel order, then what needs all of them: unique keys, sibling producers and the local sync, and the
// chip's z port role. The chip's place and ids are left for describe_chip at write time. Call after create_kernels,
// while the router builders are alive.
LocalChip describe_local_chip(const FabricBuilder& fabric_builder, const FabricManifestContext& manifest_context);

// Sets the producer the downstream edge `edge` of the router `source` implies: unless the edge ends at the target's
// tensix mux, the sender channel it lands on gets `source` as its producer. `routers` are the chip's. Fails when the
// edge lands on a router or channel the chip doesn't have, or on a channel that already has a producer.
void set_producer_from_edge(std::vector<Router>& routers, const RouterRef& source, const DownstreamEdge& edge);

// Sets the producer of each sender channel a sibling router feeds: the inverse of the routers' downstream edges, by
// set_producer_from_edge on each.
void describe_sibling_producers(std::vector<Router>& routers, FabricNodeId node);

// Each local chip's routers and chip-wide facts, described whole by describe_local_chip once the chip's kernels are
// created, and read by describe_chip when the manifest is written. The builder context owns it, since it outlives each
// FabricBuilder.
class PublishedChips {
public:
    explicit PublishedChips(size_t num_chips) : chips_by_physical_id_(num_chips) {}

    // Publishes `chip`, whose routers must be every router its builder initialized.
    void publish(ChipId physical_chip_id, LocalChip chip, uint32_t num_initialized_routers);
    bool has(ChipId physical_chip_id) const;
    const LocalChip& get(ChipId physical_chip_id) const;

private:
    std::vector<std::optional<LocalChip>> chips_by_physical_id_;
};

}  // namespace tt::tt_fabric::manifest
