// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// What a channel needs of its buffer, in slots. The one thing that passes from the hardware's measured facts
// (channel_targets.hpp) to the policy that shares a router's slots (slot_policy.hpp): the facts say nothing about who
// goes short, and the policy knows no packet size, link, channel role or ring.

#pragma once

#include <cstdint>

#include "router_limits.hpp"

namespace tt::tt_fabric::graph {

struct DepthNeeds {
    // The target: one flow alone runs at full rate through the channel.
    uint32_t full_rate = 0;
    // Under this the channel loses far more than the slots it lacks. May be more than full_rate. Not a hard limit, as
    // kMinChannelSlots is: a short router may not reach it.
    uint32_t floor = kMinChannelSlots;
    // The shallowest depth known to do without a real loss. At least the floor, and past full_rate only with it.
    uint32_t enough = kMinChannelSlots;
    // More than this is not known to help.
    uint32_t most = kMaxChannelSlots;
    // Past full_rate it uses slots only by whole completion groups (next_depth).
    bool grows_by_group = false;
    // Short of full_rate it slows its whole VC: every flow, or those that share the link.
    bool limits_its_vc = false;
};

// The next depth worth having above `slots`. A fact too, defined with them.
uint32_t next_depth(const DepthNeeds& needs, uint32_t slots);

}  // namespace tt::tt_fabric::graph
