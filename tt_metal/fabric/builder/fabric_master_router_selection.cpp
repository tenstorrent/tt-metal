// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/builder/fabric_master_router_selection.hpp"

#include <algorithm>
#include <bit>
#include <tuple>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"

namespace tt::tt_fabric {

namespace {

// The live downstreams of every VC the router forwards on, added up.
uint32_t count_forwarding_downstreams(const MasterRouterCandidate& candidate) {
    uint32_t total = 0;
    for (const uint32_t downstream_count : candidate.downstream_count_by_vc) {
        total += std::popcount(builder::live_downstream_mask(
            candidate.facing,
            candidate.is_2d_fabric,
            downstream_count,
            candidate.is_intermesh_router,
            candidate.is_intramesh_router_on_edge));
    }
    return total;
}

}  // namespace

chan_id_t pick_local_handshake_master_router(std::span<const MasterRouterCandidate> candidates) {
    TT_FATAL(!candidates.empty(), "A chip's local handshake master is chosen from at least one router");

    // Smaller sorts first, so the smallest router is the minimum. The three keys, in order:
    // 1. Whether the router is an intramesh router on an exit chip (false first): its decode also checks for leaving
    //    the mesh, which makes its kernel larger.
    // 2. How many forwarding downstreams it has: each one adds a copy of the forwarding code.
    // 3. The eth channel, so that routers tied on the first two give the lowest channel.
    const auto size_order = [](const MasterRouterCandidate& candidate) {
        return std::make_tuple(
            candidate.is_intramesh_router_on_edge, count_forwarding_downstreams(candidate), candidate.eth_chan);
    };

    const auto smallest = std::min_element(
        candidates.begin(), candidates.end(), [&](const MasterRouterCandidate& a, const MasterRouterCandidate& b) {
            return size_order(a) < size_order(b);
        });
    return smallest->eth_chan;
}

}  // namespace tt::tt_fabric
