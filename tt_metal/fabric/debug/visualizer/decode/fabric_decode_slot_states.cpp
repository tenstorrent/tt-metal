// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_slot_states.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <variant>

#include <fmt/format.h>
#include <tt_stl/overloaded.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::decode {

namespace {

// Whether the router has logged its channels' start by the time it reports `status`: it writes every record of the
// log in its first init phase, before it reports STARTED, and every status after STARTED comes later.
bool has_logged_start(EDMStatus status) {
    switch (status) {
        case EDMStatus::STARTED:
        case EDMStatus::REMOTE_HANDSHAKE_COMPLETE:
        case EDMStatus::LOCAL_HANDSHAKE_COMPLETE:
        case EDMStatus::READY_FOR_TRAFFIC:
        case EDMStatus::TERMINATED: return true;
        default: return false;
    }
}

// What the slot states of the channels one ERISC runs are read against: its copy of the log, or why it can't be read.
using EriscLog = std::variant<RouterChannelProgressLog, SlotsUnknownReason>;

// ERISC `erisc`'s log, from its status and its log's full reads. Null when the ERISC has no log: built with the log
// off.
std::optional<EriscLog> read_erisc_log(const RouterCapture& capture, const manifest::RouterFields& fields) {
    if (!fields.channel_progress_log.has_value()) {
        return std::nullopt;
    }
    const RegionValues<RouterChannelProgressLog> log_values = read_region(capture, *fields.channel_progress_log);
    if (std::holds_alternative<InactiveRegion>(log_values)) {
        return std::nullopt;
    }
    const RegionRead<EDMStatus>* status = nullptr;
    std::optional<RegionValues<EDMStatus>> status_values;
    if (fields.edm_status.has_value()) {
        status_values = read_region(capture, *fields.edm_status);
        status = find_full_read(*status_values);
    }
    if (status == nullptr) {
        return EriscLog(SlotsUnknownReason::STATUS_UNREAD);
    }
    if (!has_logged_start(status->elements.at(0))) {
        return EriscLog(SlotsUnknownReason::NOT_STARTED);
    }
    const RegionRead<RouterChannelProgressLog>* log = find_full_read(log_values);
    if (log == nullptr) {
        return EriscLog(SlotsUnknownReason::LOG_UNREAD);
    }
    return EriscLog(log->elements.at(0));
}

// The full read of a channel's count register `member` on the first ERISC that has one. Null when none does.
template <typename Fields>
std::optional<uint32_t> read_count_register(
    const RouterCapture& capture,
    const std::vector<Fields>& fields_by_erisc,
    std::optional<manifest::StreamReg<uint32_t>> Fields::* member) {
    for (const Fields& fields : fields_by_erisc) {
        const std::optional<manifest::StreamReg<uint32_t>>& stream_register = fields.*member;
        if (!stream_register.has_value()) {
            continue;
        }
        const RegionValues<uint32_t> values = read_region(capture, *stream_register);
        if (const RegionRead<uint32_t>* read = find_full_read(values)) {
            return read->elements.at(0);
        }
    }
    return std::nullopt;
}

// The index of the slot at `address` in `ring_buffer`, or null when no slot starts there.
std::optional<uint32_t> find_slot_index(const manifest::RingBuffer& ring_buffer, uint32_t address) {
    if (address < ring_buffer.address || ring_buffer.element_size == 0) {
        return std::nullopt;
    }
    const uint32_t offset = address - ring_buffer.address;
    if (offset % ring_buffer.element_size != 0 || offset / ring_buffer.element_size >= ring_buffer.num_elements) {
        return std::nullopt;
    }
    return offset / ring_buffer.element_size;
}

// The channel's compact index, as the kernel indexes its channels and the log its records: its index on its VC, after
// every lower VC's channels (RouterVcShape::flat_sender_id, flat_receiver_id).
template <typename Channel>
uint32_t find_compact_index(
    const std::vector<manifest::RouterVc>& vcs,
    std::vector<Channel> manifest::RouterVc::* channels_member,
    uint32_t vc,
    uint32_t channel) {
    uint32_t compact = channel;
    for (uint32_t lower = 0; lower < vc; ++lower) {
        compact += (vcs[lower].*channels_member).size();
    }
    return compact;
}

SenderSlots find_sender_slots(
    const RouterCapture& capture,
    const manifest::SenderChannel& sender,
    bool first_level_ack,
    uint32_t compact,
    const EriscLog& erisc_log) {
    SenderSlots slots{.credit_mode = describe_credit_mode(first_level_ack)};
    slots.free_slots = read_count_register(capture, sender.fields, &manifest::SenderChannelFields::free_slots);
    if (const auto* reason = std::get_if<SlotsUnknownReason>(&erisc_log)) {
        slots.state = *reason;
        return slots;
    }
    const SenderChannelProgressRecord& logged =
        std::get<RouterChannelProgressLog>(erisc_log).sender_channels.at(compact);
    slots.record = logged;
    if (!slots.free_slots.has_value()) {
        slots.state = SlotsUnknownReason::REGISTER_UNREAD;
        return slots;
    }
    const manifest::RingBuffer& ring_buffer = *sender.ring_buffer;
    const std::optional<uint32_t> unsent = find_slots_not_counted(*slots.free_slots, ring_buffer.num_elements);
    if (!unsent.has_value()) {
        slots.state = SlotsUnknownReason::COUNT_OUT_OF_RANGE;
        return slots;
    }
    const std::optional<uint32_t> next_slot = find_slot_index(ring_buffer, logged.next_slot_addr);
    if (!next_slot.has_value()) {
        slots.state = SlotsUnknownReason::NEXT_SLOT_OUTSIDE_RING;
        return slots;
    }
    // The counters wrap at 2^32, and the router subtracts them as unsigned, as here.
    const uint32_t credited =
        slots.credit_mode == CreditMode::FIRST_LEVEL_ACK ? logged.first_level_acked : logged.completed;
    slots.state = make_slot_ring(
        ring_buffer.num_elements,
        *next_slot,
        *unsent,
        logged.sent - credited,
        SlotState::WRITTEN_NOT_SENT,
        SlotState::SENT_AWAITING_CREDIT);
    return slots;
}

ReceiverSlots find_receiver_slots(
    const RouterCapture& capture,
    const manifest::ManifestFacts& facts,
    const manifest::ReceiverChannel& receiver,
    const manifest::RegionPathChannel& where,
    uint32_t erisc,
    uint32_t compact,
    const EriscLog& erisc_log) {
    // The VC's credit mode on the ERISC, as its pkts_sent register is read against.
    const std::string pkts_sent_path = manifest::format_fields_member_region_path(
        manifest::format_channel_region_path(where),
        erisc,
        visualizer::get_member_name<&manifest::ReceiverChannelFields::pkts_sent>());
    ReceiverSlots slots{
        .credit_mode = describe_stream_register_facts(facts, capture.get_router(), pkts_sent_path)
                           .credit_mode.value_or(CreditMode::COMPLETION)};
    slots.pkts_sent = read_count_register(capture, receiver.fields, &manifest::ReceiverChannelFields::pkts_sent);
    if (const auto* reason = std::get_if<SlotsUnknownReason>(&erisc_log)) {
        slots.state = *reason;
        return slots;
    }
    const ReceiverChannelProgressRecord& logged =
        std::get<RouterChannelProgressLog>(erisc_log).receiver_channels.at(compact);
    slots.record = logged;
    if (!slots.pkts_sent.has_value()) {
        slots.state = SlotsUnknownReason::REGISTER_UNREAD;
        return slots;
    }
    const uint32_t depth = receiver.ring_buffer->num_elements;
    if (!is_stream_count_in_range(*slots.pkts_sent, depth)) {
        slots.state = SlotsUnknownReason::COUNT_OUT_OF_RANGE;
        return slots;
    }
    if (logged.next_index >= depth) {
        slots.state = SlotsUnknownReason::NEXT_SLOT_OUTSIDE_RING;
        return slots;
    }
    // On a first-level-ack VC the ack takes the packet off the register, and packets_ready counts it until it's sent
    // on. Elsewhere packets_ready is only the router's copy of the register.
    const uint32_t arrived =
        *slots.pkts_sent + (slots.credit_mode == CreditMode::FIRST_LEVEL_ACK ? logged.packets_ready : 0);
    slots.state = make_slot_ring(
        depth,
        logged.next_index,
        arrived,
        logged.uncredited,
        SlotState::ARRIVED_NOT_SENT_ON,
        SlotState::SENT_ON_AWAITING_CREDIT);
    return slots;
}

// The finding for a channel whose log's next slot isn't in its ring, or whose counts come to more than its slots.
// `logged_next_slot` is the log's next slot as the record holds it.
std::optional<Finding> find_slot_finding(
    std::string channel_path, const SlotRingState& state, uint32_t logged_next_slot) {
    return std::visit(
        ttsl::overloaded{
            [&](SlotsUnknownReason reason) -> std::optional<Finding> {
                if (reason == SlotsUnknownReason::NEXT_SLOT_OUTSIDE_RING) {
                    return Finding{
                        .code = FindingCode::PROGRESS_LOG_NEXT_SLOT_OUTSIDE_RING,
                        .paths = {std::move(channel_path)},
                        .message = fmt::format(
                            "The log's next slot, {:#x}, isn't a slot of the channel's ring buffer", logged_next_slot)};
                }
                return std::nullopt;
            },
            [&](const SlotRing& ring) -> std::optional<Finding> {
                if (ring.overlap > 0) {
                    return Finding{
                        .code = FindingCode::SLOT_COUNTS_OVER_DEPTH,
                        .paths = {std::move(channel_path)},
                        .message = fmt::format(
                            "{} pending and {} held slots come to more than the channel's {}: {} slots are counted as "
                            "both",
                            ring.pending,
                            ring.held,
                            ring.states.size(),
                            ring.overlap)};
                }
                return std::nullopt;
            },
        },
        state);
}

}  // namespace

SlotRing make_slot_ring(
    uint32_t depth,
    uint32_t next_slot,
    uint32_t pending,
    uint32_t held,
    SlotState pending_state,
    SlotState held_state) {
    SlotRing ring{.next_slot = next_slot, .states = std::vector<std::vector<SlotState>>(depth)};
    ring.pending = std::min(pending, depth);
    ring.held = std::min(held, depth);
    ring.overlap = ring.pending + ring.held > depth ? ring.pending + ring.held - depth : 0;
    for (uint32_t i = 0; i < ring.pending; ++i) {
        ring.states[(next_slot + i) % depth].push_back(pending_state);
    }
    for (uint32_t i = 1; i <= ring.held; ++i) {
        ring.states[(next_slot + depth - i) % depth].push_back(held_state);
    }
    for (std::vector<SlotState>& slot : ring.states) {
        if (slot.empty()) {
            slot.push_back(SlotState::FREE);
        }
    }
    return ring;
}

std::optional<RouterSlots> analyze_slot_states(
    const RouterCapture& capture, const manifest::ManifestFacts& facts, std::vector<Finding>& findings) {
    const manifest::Router& router = capture.get_router();
    std::vector<std::optional<EriscLog>> logs_by_erisc;
    logs_by_erisc.reserve(router.fields.size());
    for (const manifest::RouterFields& fields : router.fields) {
        logs_by_erisc.push_back(read_erisc_log(capture, fields));
    }
    if (std::ranges::none_of(logs_by_erisc, [](const auto& log) { return log.has_value(); })) {
        return std::nullopt;
    }
    // The ERISC that runs a channel's step, when it has a log. Null when no ERISC runs it, or that one has no log.
    const auto find_channel_erisc = [&](const std::vector<uint32_t>& serviced_by) -> std::optional<uint32_t> {
        if (serviced_by.empty() || serviced_by.front() >= logs_by_erisc.size() ||
            !logs_by_erisc[serviced_by.front()].has_value()) {
            return std::nullopt;
        }
        return serviced_by.front();
    };
    const auto channel_path = [&](const manifest::RegionPathChannel& where) {
        return fmt::format("{}/{}", capture.get_path(), manifest::format_channel_region_path(where));
    };

    RouterSlots slots;
    slots.senders.resize(router.vcs.size());
    slots.receivers.resize(router.vcs.size());
    for (uint32_t vc = 0; vc < router.vcs.size(); ++vc) {
        const manifest::RouterVc& router_vc = router.vcs[vc];
        slots.senders[vc].resize(router_vc.senders.size());
        for (uint32_t channel = 0; channel < router_vc.senders.size(); ++channel) {
            const manifest::SenderChannel& sender = router_vc.senders[channel];
            const std::optional<uint32_t> erisc = find_channel_erisc(sender.serviced_by_eriscs);
            if (!sender.ring_buffer.has_value() || !erisc.has_value()) {
                continue;
            }
            SenderSlots& sender_slots = slots.senders[vc][channel].emplace(find_sender_slots(
                capture,
                sender,
                router_vc.fields.at(*erisc).first_level_ack,
                find_compact_index(router.vcs, &manifest::RouterVc::senders, vc, channel),
                *logs_by_erisc[*erisc]));
            if (std::optional<Finding> finding = find_slot_finding(
                    channel_path({.is_receiver = false, .vc = vc, .channel = channel}),
                    sender_slots.state,
                    sender_slots.record.has_value() ? sender_slots.record->next_slot_addr : 0)) {
                findings.push_back(std::move(*finding));
            }
        }
        slots.receivers[vc].resize(router_vc.receivers.size());
        for (uint32_t channel = 0; channel < router_vc.receivers.size(); ++channel) {
            const manifest::ReceiverChannel& receiver = router_vc.receivers[channel];
            const std::optional<uint32_t> erisc = find_channel_erisc(receiver.serviced_by_eriscs);
            if (!receiver.ring_buffer.has_value() || !erisc.has_value()) {
                continue;
            }
            const manifest::RegionPathChannel where{.is_receiver = true, .vc = vc, .channel = channel};
            ReceiverSlots& receiver_slots = slots.receivers[vc][channel].emplace(find_receiver_slots(
                capture,
                facts,
                receiver,
                where,
                *erisc,
                find_compact_index(router.vcs, &manifest::RouterVc::receivers, vc, channel),
                *logs_by_erisc[*erisc]));
            if (std::optional<Finding> finding = find_slot_finding(
                    channel_path(where),
                    receiver_slots.state,
                    receiver_slots.record.has_value() ? receiver_slots.record->next_index : 0)) {
                findings.push_back(std::move(*finding));
            }
        }
    }
    return slots;
}

}  // namespace tt::tt_fabric::decode
