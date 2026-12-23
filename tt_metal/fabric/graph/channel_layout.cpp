// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_layout.hpp"

#include <algorithm>
#include <optional>
#include <vector>

#include <tt_stl/assert.hpp>

#include "router_limits.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"

namespace tt::tt_fabric::graph {

namespace channel_layout_detail {  // named: the fabric library builds in unity batches

bool is_sender(const ChannelKey& key) {
    return key.role != ChannelRole::Receiver && key.role != ChannelRole::ReceiveRelay;
}

bool is_injection(const ChannelKey& key, uint32_t vc, InjectionEndpoint endpoint) {
    return key.role == ChannelRole::Injection && key.vc == vc && key.endpoint == endpoint;
}

// The wire position whose register a receive relay's queue takes, once the router's own receivers are laid out
std::optional<uint32_t> queue_position(const RouterChannelLayout& layout, const WirePositions& wire) {
    for (const uint32_t vc : {0u, 1u}) {
        if (wire.by_vc[vc].has_value() && layout.receivers[vc].empty()) {
            return wire.by_vc[vc];
        }
    }
    return std::nullopt;
}

}  // namespace channel_layout_detail

SizedRouter lay_out(
    const RouterAllocation& allocation,
    const WirePositions& wire,
    const RouterBudget& budget,
    const StreamAssignment& registers) {
    using namespace channel_layout_detail;
    TT_FATAL(
        budget.buffer_base % kRegionAlignment == 0,
        "fabric graph: buffer region start {:#x} is not {} B aligned",
        budget.buffer_base,
        kRegionAlignment);
    TT_FATAL(
        budget.slot_bytes > 0 && budget.slot_bytes % kSlotAlignment == 0,
        "fabric graph: slot size {} B is not a positive multiple of {} B",
        budget.slot_bytes,
        kSlotAlignment);

    SizedRouter sized;
    auto& layout = sized.layout;
    uint64_t base = budget.buffer_base;
    const auto add = [&](std::vector<RouterChannelLayout::Channel>& bank, const AllocatedChannel& c, uint32_t reg) {
        TT_FATAL(
            c.slots >= kMinChannelSlots && c.slots <= kMaxChannelSlots,
            "fabric graph: {} has {} slots, outside [{}, {}]",
            to_string(c.key),
            c.slots,
            kMinChannelSlots,
            kMaxChannelSlots);
        const uint64_t end = base + uint64_t{c.slots} * budget.slot_bytes;
        TT_FATAL(
            end <= budget.buffer_end,
            "fabric graph: {} [{:#x}, {:#x}) is past the end of the buffer region, {:#x}",
            to_string(c.key),
            base,
            end,
            budget.buffer_end);
        TT_FATAL(
            (end - budget.slot_bytes) / kSlotAlignment < kMaxSlotAddressUnits,
            "fabric graph: {}'s last slot address {:#x} / {} does not fit 16 bits",
            to_string(c.key),
            end - budget.slot_bytes,
            kSlotAlignment);
        TT_FATAL(reg != k_unused_stream_id, "fabric graph: {} has no stream register", to_string(c.key));
        bank.push_back({.base_address = static_cast<uint32_t>(base), .num_slots = c.slots, .credit_register = reg});
        base = end;
    };

    const bool vc2_worker = std::any_of(allocation.channels.begin(), allocation.channels.end(), [](const auto& c) {
        return is_injection(c.key, 2, InjectionEndpoint::Worker);
    });
    for (const auto& c : allocation.channels) {
        if (!is_sender(c.key)) {
            continue;
        }
        auto& senders = layout.senders.at(c.key.vc);
        const auto index = static_cast<uint32_t>(senders.size());
        add(senders, c, registers.sender_free_slots(c.key.vc, index, vc2_worker));
        sized.sender_index.emplace(c.key, index);
        if (is_injection(c.key, 0, InjectionEndpoint::Worker)) {
            layout.worker_sender = index;
        } else if (is_injection(c.key, 0, InjectionEndpoint::HostRdma)) {
            layout.host_rdma_sender = index;
        }
    }
    // in channel_order() a queue comes after its router's receivers
    for (const auto& c : allocation.channels) {
        if (is_sender(c.key)) {
            continue;
        }
        const bool queue = c.key.role == ChannelRole::ReceiveRelay;
        const uint32_t vc = queue ? 0 : c.key.vc;
        auto& receivers = layout.receivers.at(vc);
        TT_FATAL(receivers.empty(), "fabric graph: {} is a second VC{} receiver on its router", to_string(c.key), vc);
        const auto position = queue ? queue_position(layout, wire) : wire.by_vc.at(vc);
        TT_FATAL(position.has_value(), "fabric graph: {} has no wire position", to_string(c.key));
        add(receivers, c, registers.receiver_packets_received(*position));
    }
    return sized;
}

}  // namespace tt::tt_fabric::graph
