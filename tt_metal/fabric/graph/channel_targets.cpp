// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_targets.hpp"

#include <algorithm>
#include <array>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

#include "router_limits.hpp"
#include "tt_metal/fabric/builder/fabric_trid_allocator.hpp"

namespace tt::tt_fabric::graph {

namespace targets_detail {  // named: the fabric library builds in unity batches

// Blackhole, 2D mesh, VC0: the fewest slots at which each kind of channel reaches 98% of its full rate, measured one
// kind at a time with the others deep, on 400G and on 200G links; the deeper of the two. (The slower link needs about
// half as many from 6 KB up. The host cannot read a link's speed here yet.) The stock allocator's own table
// (slot_allocator::full_rate_depths_2d) has one packet size, and 16 for forwarding: 95% of full rate at 400G.
struct Depths {
    uint32_t max_payload_bytes;  // measured with the fabric's packets this large
    uint32_t worker;
    uint32_t forwarding;
    uint32_t receiver;
};
constexpr std::array<Depths, 3> kMeasured = {{
    {.max_payload_bytes = 4352, .worker = 18, .forwarding = 17, .receiver = 16},
    {.max_payload_bytes = 6208, .worker = 13, .forwarding = 13, .receiver = 10},
    {.max_payload_bytes = 8192, .worker = 10, .forwarding = 10, .receiver = 7},
}};
// On a ring the receiver is what holds the rate back: with one slot more here a router short of slots took it from the
// ring's receivers and ran slower.
constexpr uint32_t kMaxRingForwarding = 16;

// Not measured by packet size: the stock allocator's depths, for small packets. For larger ones 1D's and VC1's shrink
// as VC0's depth of the same kind; VC2's is a starting value at any size.
constexpr auto kVc0In1d = slot_allocator::vc0_full_rate_depths_1d;
constexpr auto kVc1 = slot_allocator::full_rate_depths_2d[1];
constexpr uint32_t kVc2 = slot_allocator::full_rate_depths_2d[2].receiver;

// A size between two rows takes the smaller packets' row, which is the deeper; past the last, the last.
const Depths& row_for(uint32_t max_payload_bytes) {
    const Depths* row = &kMeasured.front();
    for (const auto& r : kMeasured) {
        if (r.max_payload_bytes <= max_payload_bytes) {
            row = &r;
        }
    }
    return *row;
}

// The shallowest depth without a real loss, and the full-rate depth it was measured beside, both with 4 KB fabric
// packets. For another target (larger packets, 1D) it is taken in the same proportion, which is not measured.
// Boundaries of what was tested, not limits of the hardware.
struct Enough {
    uint32_t slots;
    uint32_t of;
};
constexpr Enough kWorkerEnough{12, 18};  // 10 and 11 lose: facing a receiver of 16 off a ring, and on a ring
// As fast as stock on a ring. Off one also, but for one two-hop flow facing a receiver of 16: 3.6% under stock's 8
// and 8.
constexpr Enough kForwardingEnough{9, 17};
constexpr Enough kRingReceiverEnough{9, 16};   // 8, stock's depth there, is slower
constexpr Enough kReceiverEnough{8, 16};       // a choice: 7 to 10 give every measured router the same slots
constexpr Enough kVc1ForwardingEnough{5, 10};  // as fast as stock or faster; 2 to 4 lost 15 to 59%
constexpr Enough kVc1ReceiverEnough{5, 8};     // off a ring; on one its floor is more
constexpr Enough kVc2Enough{3, 4};             // not measured

Enough enough_for(const ChannelKey& key, bool on_ring) {
    if (key.vc == 2 && key.role != ChannelRole::SendRelay) {
        return kVc2Enough;
    }
    switch (key.role) {
        case ChannelRole::Injection:
            return key.endpoint == InjectionEndpoint::HostRdma ? kForwardingEnough : kWorkerEnough;
        case ChannelRole::Forwarding: return key.vc == 0 ? kForwardingEnough : kVc1ForwardingEnough;
        case ChannelRole::Receiver:
            return key.vc != 0 ? kVc1ReceiverEnough : on_ring ? kRingReceiverEnough : kReceiverEnough;
        case ChannelRole::SendRelay: return kForwardingEnough;  // as its target
        case ChannelRole::ReceiveRelay: return kVc2Enough;
    }
    TT_THROW("fabric graph: no depth that is enough for {}", to_string(key));
}

uint32_t scaled(uint32_t small_packets, uint32_t measured, uint32_t measured_small) {
    return std::max((small_packets * measured + measured_small - 1) / measured_small, kMinChannelSlots);
}

}  // namespace targets_detail

uint32_t full_rate_target(const ChannelFacts& facts, const TargetConditions& conditions) {
    using namespace targets_detail;
    const auto& key = facts.key;
    const auto& row = row_for(conditions.max_payload_bytes);
    const auto& small = kMeasured.front();
    auto vc0 = row;
    if (!conditions.is_2d) {
        // a 1D router serves fewer channels a pass, so its credits come back over more packets
        vc0.worker = scaled(kVc0In1d.worker, row.worker, small.worker);
        vc0.forwarding = scaled(kVc0In1d.forwarding, row.forwarding, small.forwarding);
        vc0.receiver = scaled(kVc0In1d.receiver, row.receiver, small.receiver);
    } else if (facts.on_ring) {
        vc0.forwarding = std::min(vc0.forwarding, kMaxRingForwarding);
    }
    switch (key.role) {
        case ChannelRole::Injection:
            if (key.vc == 0) {
                // host RDMA has no measurement of its own: priced as forwarding, as the stock allocator does
                return key.endpoint == InjectionEndpoint::HostRdma ? vc0.forwarding : vc0.worker;
            }
            if (facts.neighbor_exchange && key.endpoint == InjectionEndpoint::Worker) {
                return kVc2;
            }
            break;
        case ChannelRole::Forwarding:
            return key.vc == 0   ? vc0.forwarding
                   : key.vc == 1 ? scaled(kVc1.forwarding, row.forwarding, small.forwarding)
                                 : kVc2;
        case ChannelRole::Receiver:
            return key.vc == 0   ? vc0.receiver
                   : key.vc == 1 ? scaled(kVc1.receiver, row.receiver, small.receiver)
                                 : kVc2;
        case ChannelRole::SendRelay: return vc0.forwarding;  // it carries the traffic of another plane's senders
        case ChannelRole::ReceiveRelay: return kVc2;         // it lands VC2 arrivals
    }
    TT_THROW("fabric graph: no full-rate target for {}", to_string(key));
}

DepthNeeds needs_at(const ChannelKey& key, bool on_ring, uint32_t full_rate, const TargetConditions& conditions) {
    DepthNeeds needs{.full_rate = full_rate};
    const bool receives = key.role == ChannelRole::Receiver || key.role == ChannelRole::ReceiveRelay;
    if (receives && on_ring) {
        needs.floor = kRingReceiverSlots;
        needs.most = std::max(full_rate, kMostRingReceiverSlots);
        needs.limits_its_vc = true;
    } else if (receives) {
        needs.most = std::max(full_rate, kMostReceiverSlots);
        needs.grows_by_group = true;  // on a ring a receiver credits each slot by itself
        // Under 16 slots it credits two at a time rather than four: slower for flows that share the link, faster for
        // one flow over several hops behind shallow senders. The first is the larger loss on a fabric with rings, the
        // second on one without. Measured on VC0 only.
        needs.limits_its_vc = conditions.has_rings && key.vc == 0 && key.role == ChannelRole::Receiver;
    }
    const auto [slots, of] = targets_detail::enough_for(key, on_ring);
    needs.enough = std::max(targets_detail::scaled(slots, full_rate, of), needs.floor);
    return needs;
}

uint32_t next_depth(const DepthNeeds& needs, uint32_t slots) {
    ++slots;
    // a receiver credits its slots a group at a time, and a group left part full at the end of its buffer costs rate
    while (needs.grows_by_group && slots > needs.full_rate &&
           slots % trid_allocator::completion_group_size({.slots = slots}) != 0) {
        ++slots;
    }
    return slots;
}

std::map<ChannelKey, DepthNeeds> depth_needs(const ChannelInventory& inventory, const TargetConditions& conditions) {
    std::map<ChannelKey, DepthNeeds> out;
    for (const auto& f : inventory.channels) {
        if (holds_storage(f)) {
            out.emplace(f.key, needs_at(f.key, f.on_ring, full_rate_target(f, conditions), conditions));
        }
    }
    return out;
}

std::string describe_targets(const TargetConditions& conditions) {
    using namespace targets_detail;
    const uint32_t row = row_for(conditions.max_payload_bytes).max_payload_bytes;
    // the first row was measured with every smaller packet too, in slots its size
    const bool measured =
        conditions.max_payload_bytes == row || conditions.max_payload_bytes < kMeasured.front().max_payload_bytes;
    return fmt::format(
        "{} B packets, VC0 depths {} {} B",
        conditions.max_payload_bytes,
        !conditions.is_2d ? "estimated for 1D from"
        : measured        ? "measured at"
                          : "not measured, taken from",
        row);
}

}  // namespace tt::tt_fabric::graph
