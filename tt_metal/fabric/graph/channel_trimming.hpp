// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Channel trimming where each router sizes its own channels: a step of the graph build, after the wiring rules left out
// the turns no route takes and before the routers are sized. It takes out the forwarding senders a workload's profile
// shows unused, so everything after it sees a smaller graph.
//
// Pruning is proven from the routes; trimming is only observed. A workload that needs a turn its profile never saw
// stalls there, so trimming runs only with a profile or an override.
//
// A capture's bitfields are in the stock layout's sender ids, whatever sized the captured fabric, and the capture names
// each router and sender. The names are checked here; the ids are what the rows are read by.

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "channel_graph_lowering.hpp"
#include "fabric_graph_types.hpp"
#include "fabric_wiring_rules.hpp"
#include "tt_metal/fabric/channel_trimming_import.hpp"

namespace tt::tt_fabric::graph {

// What the captured fabric's profile says, and the overrides on top of it. No profile: every channel counts as used.
struct TrimmingProfile {
    std::optional<ChannelTrimmingOverrideMap> rows;
    CapturedRouterMap routers;
    ChannelTrimmingGlobalOverrides overrides;
};

// The key of a router's row (make_override_key); none for another host's router.
using RowKeyOf = std::function<std::optional<uint64_t>(RouterIndex)>;

// A router as a capture names it, its senders in the graph's order; `channel` is left 0.
CapturedRouter captured_router(const LogicalGraph& graph, RouterIndex router, const WiringOptions& options);

// This host's routers' rows, in stock's ids, with the overrides applied. A router of a chip the profile leaves out has
// no row, unless an override gives it one. Fails, naming the router and channel, on a profile that isn't this fabric's.
std::map<RouterIndex, ChannelTrimmingOverrides> trimming_rows(
    const LogicalGraph& graph, const TrimmingProfile& profile, const RowKeyOf& key_of, const WiringOptions& options);

// Takes out the VC0 and VC1 forwarding senders the rows show unused, with their edges, and records each on the router
// that fed it (LogicalRouter::trimmed_turns). Workers, host RDMA and receivers stay. Returns the names of what it took.
std::vector<std::string> trim(
    LogicalGraph& graph, const std::map<RouterIndex, ChannelTrimmingOverrides>& rows, const WiringOptions& options);

// A row of trimming_rows in the router's own channel numbers. `router` is captured_router with `channel` filled in.
// A receiver that still has a turn (its sender was forced on, or its chip's rows are partial) is kept as one that
// forwards: its downstream waits for it to connect.
ChannelTrimmingOverrides in_own_channels(
    const ChannelTrimmingOverrides& row, const CapturedRouter& router, const std::vector<uint32_t>& forwarding_vcs);

}  // namespace tt::tt_fabric::graph
