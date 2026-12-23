// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_allocator.hpp"

#include <algorithm>
#include <cstdlib>
#include <numeric>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

#include "router_limits.hpp"
#include "tt_metal/fabric/builder/fabric_trid_allocator.hpp"

namespace tt::tt_fabric::graph {

namespace allocator_detail {  // named: the fabric library builds in unity batches

bool receives(const AllocatedChannel& c) {
    return c.key.role == ChannelRole::Receiver || c.key.role == ChannelRole::ReceiveRelay;
}

uint32_t used(const std::vector<AllocatedChannel>& channels) {
    return std::accumulate(
        channels.begin(), channels.end(), 0u, [](uint32_t sum, const auto& c) { return sum + c.slots; });
}

// The most slots a channel gets. A ring's receiver stops at its target: a sender entering the ring uses no more of it
// (bubble_flow_control_injection_max_far_receiver_occupancy), and past 16 slots its transaction IDs are shared.
uint32_t most_slots(const AllocatedChannel& c) {
    if (std::getenv("TT_FDP_STOP_AT_TARGET") != nullptr) {
        return c.target;
    }
    if (!receives(c)) {
        return kMaxChannelSlots;
    }
    return c.on_ring ? c.target : std::max(c.target, kMaxReceiverSlotsPastTarget);
}

// How many slots a channel grows by at a time. A receiver past its target takes whole completion groups: it credits its
// slots a group at a time, and a group left part full at the end of its ring costs rate.
uint32_t growth_step(const AllocatedChannel& c) {
    uint32_t slots = c.slots + 1;
    if (receives(c) && c.slots >= c.target) {
        while (slots % trid_allocator::completion_group_size({.slots = slots}) != 0) {
            ++slots;
        }
    }
    return slots - c.slots;
}

// Hands out what is left, each time to the channel with the least for its target; the first in order on a tie. So no
// channel passes its target before every channel has its own.
void fill(std::vector<AllocatedChannel>& channels, uint32_t budget) {
    uint32_t left = budget - used(channels);
    while (left > 0) {
        AllocatedChannel* next = nullptr;
        for (auto& c : channels) {
            const uint32_t step = growth_step(c);
            if (step <= left && c.slots + step <= most_slots(c) &&
                (next == nullptr || c.slots * next->target < next->slots * c.target)) {
                next = &c;
            }
        }
        if (next == nullptr) {
            return;
        }
        const uint32_t step = growth_step(*next);
        next->slots += step;
        left -= step;
    }
}

}  // namespace allocator_detail

void share_slots(std::vector<AllocatedChannel>& channels, uint32_t budget) {
    using namespace allocator_detail;
    std::sort(channels.begin(), channels.end(), [](const auto& a, const auto& b) {
        return channel_order(a.key) < channel_order(b.key);
    });
    for (auto& c : channels) {
        TT_FATAL(
            c.target >= kMinChannelSlots && c.target <= kMaxChannelSlots,
            "fabric graph: {} has a target of {} slots, outside [{}, {}]",
            to_string(c.key),
            c.target,
            kMinChannelSlots,
            kMaxChannelSlots);
        c.slots = kMinChannelSlots;
    }
    if (used(channels) > budget) {
        std::string names;
        for (const auto& c : channels) {
            names += fmt::format("{}{}", names.empty() ? "" : ", ", to_string(c.key));
        }
        TT_THROW(
            "fabric graph: a router's {} channels need {} slots at {} each, its buffer region holds {}: {}",
            channels.size(),
            used(channels),
            kMinChannelSlots,
            budget,
            names);
    }
    auto floors = channels;
    for (auto& c : floors) {
        const uint32_t floor = std::min(kRingReceiverSlots, c.target);
        if (c.on_ring && receives(c) && used(floors) - c.slots + floor <= budget) {
            c.slots = floor;
        }
    }
    channels = floors;
    fill(channels, budget);
    for (size_t i = 0; i < channels.size(); ++i) {
        const auto receiver = channels[i];
        if (!receiver.on_ring || !receives(receiver) || receiver.slots >= receiver.target) {
            continue;
        }
        auto deeper = floors;
        deeper[i].slots = receiver.target;
        if (used(deeper) > budget) {
            continue;
        }
        const auto deeper_floors = deeper;
        fill(deeper, budget);
        const bool senders_keep_enough = std::all_of(deeper.begin(), deeper.end(), [&](const auto& c) {
            return receives(c) || c.key.vc != receiver.key.vc || c.slots >= std::min(kRingSenderSlots, c.target);
        });
        if (senders_keep_enough) {
            floors = deeper_floors;
            channels = deeper;
        }
    }
}

std::map<RouterKey, RouterAllocation> allocate_routers(
    const ChannelInventory& inventory, const TargetConditions& conditions, uint32_t budget) {
    std::map<RouterKey, RouterAllocation> out;
    for (const auto& f : inventory.channels) {
        if (!f.owned) {
            continue;  // another host's router: this graph may hold it only in part
        }
        auto& router = out[f.key.router];
        router.router = f.key.router;
        if (f.needs_storage) {
            router.channels.push_back({.key = f.key, .target = full_rate_target(f, conditions), .on_ring = f.on_ring});
        } else {
            router.excluded.emplace_back(f.key, f.no_storage_reason);
        }
    }
    for (auto& [key, router] : out) {
        share_slots(router.channels, budget);
    }
    return out;
}

std::string describe_shortfall(const std::map<RouterKey, RouterAllocation>& routers) {
    size_t short_routers = 0;
    const AllocatedChannel* worst = nullptr;
    for (const auto& [key, router] : routers) {
        bool is_short = false;
        for (const auto& c : router.channels) {
            is_short |= c.slots < c.target;
            if (c.slots < c.target && (worst == nullptr || c.slots * worst->target < worst->slots * c.target)) {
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
        worst->target);
}

}  // namespace tt::tt_fabric::graph
