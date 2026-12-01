// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "fabric_graph_types.hpp"
#include "fabric_wiring_rules.hpp"
#include "tt_metal/fabric/builder/protected_domain_effect.hpp"

namespace tt::tt_fabric::graph {

// Each router's channel slots: how many senders per VC, and the slot each channel takes. No addresses yet.
struct ChannelGraph {
    LogicalGraph logical;
    std::vector<std::vector<uint32_t>> sender_counts;  // [router][vc]
    std::vector<uint32_t> index_in_vc;                 // [channel]
    std::vector<bool> enters_ring;                     // [channel] sender that acquires a protected ring
    std::map<FabricNodeId, PerDirectionCapabilities> chips;  // each chip's port capabilities
};

// A router gets the senders it uses (at least one per fabric VC, so the kernel sees every VC). Its slots on a VC are
// numbered from 0 with no gaps on VC0 and VC1: the worker first, then the producers in the stock direction order.
// VC2 slots keep their stock positions.
ChannelGraph lower_to_channels(LogicalGraph logical, Topology topology);

// The chip's protected-ring queries, for express meshes. On device: make_protected_ring_queries.
using RingQueries = std::function<ProtectedRingQueries(const FabricNodeId&)>;

// Which senders acquire a protected ring (the kernel's injection flag, for bubble flow control): the
// stock injection policy, asked about each channel's producer.
void mark_ring_entries(ChannelGraph& cg, const WiringOptions& options, const RingQueries& ring_queries);

}  // namespace tt::tt_fabric::graph
