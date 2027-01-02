// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_allocator.hpp"

#include <algorithm>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

#include "router_limits.hpp"
#include "slot_policy.hpp"

namespace tt::tt_fabric::graph {

void allocate_router(std::vector<AllocatedChannel>& channels, uint32_t budget) {
    std::sort(channels.begin(), channels.end(), [](const auto& a, const auto& b) {
        return channel_order(a.key) < channel_order(b.key);
    });
    for (const auto& c : channels) {
        const auto& n = c.needs;
        const auto in_range = [&](uint32_t slots) { return slots >= kMinChannelSlots && slots <= n.most; };
        TT_FATAL(
            n.most <= kMaxChannelSlots && in_range(n.full_rate) && in_range(n.floor) && in_range(n.enough) &&
                n.enough <= std::max(n.full_rate, n.floor),
            "fabric graph: {}'s needs contradict each other or the hardware: full rate {}, floor {}, most {}, "
            "enough {} slots, a channel holds {} to {}",
            to_string(c.key),
            n.full_rate,
            n.floor,
            n.most,
            n.enough,
            kMinChannelSlots,
            kMaxChannelSlots);
    }
    if (channels.size() * kMinChannelSlots > budget) {
        std::string names;
        for (const auto& c : channels) {
            names += fmt::format("{}{}", names.empty() ? "" : ", ", to_string(c.key));
        }
        TT_THROW(
            "fabric graph: a router's {} channels need {} slots at {} each, its buffer region holds {}: {}",
            channels.size(),
            channels.size() * kMinChannelSlots,
            kMinChannelSlots,
            budget,
            names);
    }
    std::vector<DepthNeeds> needs;
    needs.reserve(channels.size());
    for (const auto& c : channels) {
        needs.push_back(c.needs);
    }
    const auto slots = share_slots(needs, budget);
    for (size_t i = 0; i < channels.size(); ++i) {
        channels[i].slots = slots[i];
    }
}

std::map<RouterKey, RouterAllocation> allocate_routers(
    const ChannelInventory& inventory, const std::map<ChannelKey, DepthNeeds>& needs, uint32_t budget) {
    std::map<RouterKey, RouterAllocation> out;
    for (const auto& f : inventory.channels) {
        if (holds_storage(f)) {
            auto& router = out[f.key.router];
            router.router = f.key.router;
            router.channels.push_back({.key = f.key, .needs = needs.at(f.key)});
        }
    }
    for (auto& [key, router] : out) {
        allocate_router(router.channels, budget);
    }
    return out;
}

std::string describe_shortfall(const std::map<RouterKey, RouterAllocation>& routers) {
    size_t short_routers = 0;
    const AllocatedChannel* worst = nullptr;
    for (const auto& [key, router] : routers) {
        bool is_short = false;
        for (const auto& c : router.channels) {
            const uint32_t target = c.needs.full_rate;
            is_short |= c.slots < target;
            if (c.slots < target && (worst == nullptr || c.slots * worst->needs.full_rate < worst->slots * target)) {
                worst = &c;
            }
        }
        short_routers += is_short;
    }
    if (worst == nullptr) {
        return fmt::format("all {} routers have full-rate depth on every channel", routers.size());
    }
    return fmt::format(
        "{} of {} routers are short of full-rate depth, {} the most: {} of {} slots",
        short_routers,
        routers.size(),
        to_string(worst->key),
        worst->slots,
        worst->needs.full_rate);
}

}  // namespace tt::tt_fabric::graph
