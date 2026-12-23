// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// A channel's full-rate target: the buffer depth past which it gets no faster, by what the channel does and the largest
// packet the fabric carries. Bigger packets take longer on the wire, so fewer of them cover a credit's round trip.

#pragma once

#include <cstdint>
#include <string>

#include "channel_inventory.hpp"

namespace tt::tt_fabric::graph {

struct TargetConditions {
    uint32_t max_payload_bytes = 0;
    bool is_2d = true;
};

// Fails for a channel the wiring never builds (such as a VC1 injection channel), so a new kind of channel cannot get
// another kind's target unnoticed.
uint32_t full_rate_target(const ChannelFacts& facts, const TargetConditions& conditions);

// Where these conditions' targets come from, for the log: measured at this packet size, or taken from another.
std::string describe_targets(const TargetConditions& conditions);

}  // namespace tt::tt_fabric::graph
