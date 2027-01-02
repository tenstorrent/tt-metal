// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "slot_policy.hpp"

#include <algorithm>
#include <numeric>
#include <optional>

#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::graph {

namespace slot_policy_detail {  // named: the fabric library builds in unity batches

using Needs = std::vector<DepthNeeds>;
using Slots = std::vector<uint32_t>;

uint32_t left_of(uint32_t budget, const Slots& slots) {
    return budget - std::accumulate(slots.begin(), slots.end(), 0u);
}

// Raises the channels under their floor a slot at a time, the one with the fewest first: where a router is too short
// for all of the floors, two channels get the same.
void raise_to_floors(const Needs& needs, Slots& slots, uint32_t budget) {
    for (uint32_t left = left_of(budget, slots); left > 0; --left) {
        std::optional<size_t> lowest;
        for (size_t i = 0; i < needs.size(); ++i) {
            if (slots[i] < needs[i].floor && (!lowest || slots[i] < slots[*lowest])) {
                lowest = i;
            }
        }
        if (!lowest) {
            return;
        }
        ++slots[*lowest];
    }
}

// Hands out what is left, each time to the channel with the least for its full rate, none past its `limit`.
void fill(const Needs& needs, Slots& slots, uint32_t budget, uint32_t DepthNeeds::* limit) {
    uint32_t left = left_of(budget, slots);
    while (left > 0) {
        std::optional<size_t> next;
        for (size_t i = 0; i < needs.size(); ++i) {
            const uint32_t depth = next_depth(needs[i], slots[i]);
            if (depth - slots[i] <= left && depth <= needs[i].*limit &&
                (!next || slots[i] * needs[*next].full_rate < slots[*next] * needs[i].full_rate)) {
                next = i;
            }
        }
        if (!next) {
            return;
        }
        const uint32_t depth = next_depth(needs[*next], slots[*next]);
        left -= depth - slots[*next];
        slots[*next] = depth;
    }
}

void fill_what_limits_a_vc(const Needs& needs, Slots& slots, uint32_t budget) {
    for (size_t i = 0; i < needs.size(); ++i) {
        const uint32_t full_rate = needs[i].full_rate;
        if (needs[i].limits_its_vc && slots[i] < full_rate && full_rate - slots[i] <= left_of(budget, slots)) {
            slots[i] = full_rate;
        }
    }
}

}  // namespace slot_policy_detail

std::vector<uint32_t> share_slots(const std::vector<DepthNeeds>& needs, uint32_t budget) {
    using namespace slot_policy_detail;
    TT_FATAL(
        needs.size() * kMinChannelSlots <= budget,
        "fabric graph: {} channels do not fit in {} slots",
        needs.size(),
        budget);
    Slots slots(needs.size(), kMinChannelSlots);
    raise_to_floors(needs, slots, budget);
    fill(needs, slots, budget, &DepthNeeds::enough);
    fill_what_limits_a_vc(needs, slots, budget);
    fill(needs, slots, budget, &DepthNeeds::most);
    return slots;
}

}  // namespace tt::tt_fabric::graph
