// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "fabric_graph_types.hpp"
#include "fabric_wiring_rules.hpp"

namespace tt::tt_fabric::graph {

struct ValidationLimits {
    uint32_t max_sender_channels_per_vc = 0;  // 0 = no limit
    uint32_t max_receiver_channels_per_vc = 0;
};

// Every problem found: missing or wrong eth edges, unfed forwarding senders, noc edges that leave
// the chip or that the rules don't wire, and channel counts over the limits.
std::vector<std::string> find_problems(
    const LogicalGraph& graph, const WiringRules& rules, const ValidationLimits& limits);

void validate(const LogicalGraph& graph, const WiringRules& rules, const ValidationLimits& limits);

// Whether a router does something on a VC (runs first-level ACKs, bubble flow control).
using RouterVcPredicate = std::function<bool(RouterIndex, uint32_t)>;

// A sender that waits for first-level ACKs must feed a receiver of its own VC whose router sends them.
std::vector<std::string> first_level_ack_problems(const LogicalGraph& graph, const RouterVcPredicate& first_level_ack);

// Bubble flow control counts the far receiver's free slots, which first-level ACKs return: a ring entry on a router
// running bubble flow control on its VC needs first-level ACKs on that VC.
std::vector<std::string> bubble_flow_control_ack_problems(
    const LogicalGraph& graph,
    const std::vector<bool>& enters_ring,
    const RouterVcPredicate& runs_bubble_flow_control,
    const RouterVcPredicate& first_level_ack);

// On each VC with bubble flow control, every sender into one of the graph's rings either continues along it or is a
// ring entry; on every VC, no edge steps down to a lower VC.
using VcPredicate = std::function<bool(uint32_t)>;
std::vector<std::string> bubble_flow_control_problems(
    const LogicalGraph& graph, const std::vector<bool>& enters_ring, const VcPredicate& runs_bubble_flow_control);

}  // namespace tt::tt_fabric::graph
