// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_targets.hpp"

#include <algorithm>
#include <array>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

#include "router_limits.hpp"
#include "tt_metal/fabric/builder/fabric_slot_allocator.hpp"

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
