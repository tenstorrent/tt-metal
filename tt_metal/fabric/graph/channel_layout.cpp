// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_layout.hpp"

#include <algorithm>
#include <set>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"

namespace tt::tt_fabric::graph {

namespace channel_layout_detail {  // named: the fabric library builds in unity batches

bool is_injection(const PlacedChannel& c, uint32_t vc, InjectionEndpoint endpoint) {
    return c.key.role == ChannelRole::Injection && c.key.vc == vc && c.key.endpoint == endpoint;
}

// The wire position whose register the router's queue takes
std::optional<uint32_t> queue_register_position(const RouterLayout& placed, const WirePositions& wire) {
    std::set<uint32_t> taken;
    for (const auto& c : placed.channels) {
        if (c.bank == PlacedChannel::Bank::Receiver) {
            taken.insert(c.index);
        }
    }
    for (const uint32_t vc : {0u, 1u}) {
        if (wire.by_vc[vc].has_value() && !taken.contains(*wire.by_vc[vc])) {
            return wire.by_vc[vc];
        }
    }
    return std::nullopt;
}

}  // namespace channel_layout_detail

RouterChannelLayout to_channel_layout(
    const RouterLayout& placed, const ChannelInventory& inventory, const StreamAssignment& registers) {
    using channel_layout_detail::is_injection;
    RouterChannelLayout layout;
    const bool vc2_worker = std::any_of(placed.channels.begin(), placed.channels.end(), [](const auto& c) {
        return is_injection(c, 2, InjectionEndpoint::Worker);
    });
    const auto add = [](std::vector<RouterChannelLayout::Channel>& bank, const PlacedChannel& c, uint32_t reg) {
        TT_FATAL(reg != k_unused_stream_id, "fabric graph: {} has no stream register", to_string(c.key));
        bank.push_back({.base_address = c.base, .num_slots = c.slots, .credit_register = reg});
    };
    for (const auto& c : placed.channels) {
        auto& receivers = layout.receivers.at(c.vc);
        switch (c.bank) {
            case PlacedChannel::Bank::Sender: {
                auto& senders = layout.senders.at(c.vc);
                TT_FATAL(c.index == senders.size(), "fabric graph: {} is placed out of order", to_string(c.key));
                TT_FATAL(
                    !is_injection(c, 2, InjectionEndpoint::Worker) || c.index == 0,
                    "fabric graph: {} is not VC2's first sender",
                    to_string(c.key));
                add(senders, c, registers.sender_free_slots(c.vc, c.index, vc2_worker));
                if (is_injection(c, 0, InjectionEndpoint::Worker)) {
                    layout.worker_sender = c.index;
                } else if (is_injection(c, 0, InjectionEndpoint::HostRdma)) {
                    layout.host_rdma_sender = c.index;
                }
                break;
            }
            case PlacedChannel::Bank::Receiver:
                TT_FATAL(
                    inventory.wire.by_vc.at(c.vc) == c.index && receivers.empty(),
                    "fabric graph: {} is placed at receiver {}, not at its wire position",
                    to_string(c.key),
                    c.index);
                add(receivers, c, registers.receiver_packets_received(c.index));
                break;
            case PlacedChannel::Bank::LocalQueue: {
                TT_FATAL(
                    layout.receivers[0].empty(),
                    "fabric graph: {} is a second VC0 receiver on its router",
                    to_string(c.key));
                const auto position = channel_layout_detail::queue_register_position(placed, inventory.wire);
                TT_FATAL(position.has_value(), "fabric graph: no wire position is free for {}", to_string(c.key));
                add(layout.receivers[0], c, registers.receiver_packets_received(*position));
                break;
            }
        }
    }
    return layout;
}

}  // namespace tt::tt_fabric::graph
