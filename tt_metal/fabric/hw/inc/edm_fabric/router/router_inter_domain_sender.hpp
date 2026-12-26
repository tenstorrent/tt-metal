// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Forwarding channels out of line: an inter-domain router's, and VC2's wherever VC2 forwards over the domain. Included
// by router_sender.hpp, after the channel states it visits.

namespace fabric_router::sender {

// VC's forwarding channels MASK, one copy for all: their constants are data. Inlined per channel, an inter-domain
// router's VC0 and VC1 channels (out of the domain from this mesh and from another) did not fit its kernel space, nor
// did VC2's four on the domain's routers with telemetry. VC0 and VC1 stay inlined elsewhere: only inter-domain traffic
// pays for the call. Not where a channel needs first-level acks or the bubble's free slots.
template <uint32_t MASK, size_t VC>
constexpr bool forwards_out_of_line = (is_inter_domain_router || (vc2_forwards && VC == 2)) && [] {
    for (size_t ch = 0; ch < NUM_SENDER_CHANNELS; ch++) {
        if (((MASK >> ch) & 1u) != 0 &&
            (is_vc_first_level_ack_enabled[vc_of_sender_channel(ch)] ||
             (enable_deadlock_avoidance && sender_channel_is_traffic_injection_channel[ch]))) {
            return false;
        }
    }
    return true;
}();
struct ForwardingChannelConstants {
    uint32_t first_slot_addr;
    uint32_t last_slot_addr;
    uint32_t completion_counter_addr;
    uint32_t free_slots_stream;
    uint32_t ch;
    split_send::Ledger ledger;  // an inter-domain router's (router_inter_domain_split.hpp)
};
template <size_t CH>
constexpr ForwardingChannelConstants forwarding_channel_constants() {
    static_assert(
        !SenderChannel<CH>::worker && !SenderChannel<CH>::first_level_ack &&
        SenderChannel<CH>::remote_free_slots_to_send == 1);
    return {
        SenderChannel<CH>::first_slot_addr,
        SenderChannel<CH>::last_slot_addr,
        SenderChannel<CH>::completion_counter_addr,
        SenderChannel<CH>::free_slots_stream,
        CH,
        split_send::ledger_of<CH>()};
}

// visit_channel_with_work's, for a forwarding channel given by its constants, into the remote receiver channel whose
// packets-received register is PACKETS_RECEIVED_STREAM (one copy for all of an inter-domain router's VCs)
template <uint32_t PACKETS_RECEIVED_STREAM, typename Remote>
__attribute__((noinline)) void visit_forwarding_channel_out_of_line(
    const ForwardingChannelConstants& c,
    SenderChannelProgress& progress,
    uint64_t upstream_free_slots_addr,
    uint32_t& channels_in_flight,
    bool has_packet,
    Remote& remote,
    bool& send_yielded) {
    if (has_packet && remote.has_room(1)) {
        const uint32_t slot_addr = progress.next_slot_addr;
        auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(slot_addr);
        const uint32_t size = header->get_payload_size_excluding_header() + sizeof(PACKET_HEADER_TYPE);
        if constexpr (!skip_src_ch_id_update) {
            header->src_ch_id = static_cast<uint8_t>(c.ch);
        }
        if (txq_busy(read_txq_status(sender_txq_id))) {
            send_yielded = true;
        } else {
            // an inter-domain router's packet too large for a peer slot goes as pieces (split_send::send), one
            // packets-received update for them all; none when the peer lacks the slots for them
            bool sent = true;
            bool split = false;
            if constexpr (is_inter_domain_router) {
                const uint32_t payload = size - sizeof(PACKET_HEADER_TYPE);
                if (payload > split_send::peer_payload) {
                    sent = split_send::send(slot_addr, payload, 1, remote, c.ledger, progress.sent, progress.completed);
                    split = true;
                }
            }
            if (!split) {
                internal_::eth_send_packet_bytes_unsafe(sender_txq_id, slot_addr, remote.next_slot_addr(), size);
                remote.take_slot();
            }
            if (sent) {
                progress.next_slot_addr =
                    slot_addr == c.last_slot_addr ? c.first_slot_addr : slot_addr + channel_buffer_size;
                increment_local_update_ptr_val(c.free_slots_stream, 1);
                while (internal_::eth_txq_is_busy(sender_txq_id)) {
                }
                if (!split) {
                    remote_update_ptr_val<PACKETS_RECEIVED_STREAM, sender_txq_id>(1);
                }
                progress.sent++;
                if constexpr (telemetry::counts_sent) {
                    telemetry::note_sent(size);
                }
            }
        }
    }
    if (progress.sent != progress.completed) {
        const uint32_t reported = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c.completion_counter_addr);
        uint32_t completions = 0;
        if constexpr (is_inter_domain_router) {
            completions = split_send::take_completions(
                reported, progress.pieces_completed, progress.sent, progress.completed, c.ledger, remote);
        } else {
            completions = credits_since(reported, progress.completed, progress.sent);
        }
        if (completions != 0) {
            if constexpr (!is_inter_domain_router) {
                remote.add_free_slots(completions);
            }
            progress.completed += completions;
            noc_inline_dw_write<InlineWriteDst::REG, true>(
                upstream_free_slots_addr,
                pack_value_for_inc_on_write_stream_reg_write(completions),
                INLINE_WRITE_ALL_BYTES,
                tt::tt_fabric::worker_handshake_noc);
        }
    }
    const uint32_t bit = 1u << c.ch;
    channels_in_flight = progress.sent != progress.completed ? channels_in_flight | bit : channels_in_flight & ~bit;
}

// visit_forwarding_channels, out of line (visit_forwarding_channel_out_of_line)
template <uint32_t MASK, typename Remote>
FORCE_INLINE void visit_forwarding_channels_out_of_line(
    SenderChannelStates& states, uint32_t holding, uint32_t& channels_in_flight, Remote& remote, bool& send_yielded) {
    if constexpr (MASK != 0) {
        constexpr size_t CH = lowest_bit(MASK);
        const bool has_packet = ((holding >> CH) & 1u) != 0;
        if (has_packet || ((channels_in_flight >> CH) & 1u) != 0) {
            static constexpr ForwardingChannelConstants constants = forwarding_channel_constants<CH>();
            auto& state = states.forwarding.template get<CH>();
            visit_forwarding_channel_out_of_line<
                RemoteReceiverChannel<remote_progress_vc<SenderChannel<CH>::vc>>::packets_received_stream>(
                constants,
                state.progress,
                state.upstream_free_slots_addr,
                channels_in_flight,
                has_packet,
                remote,
                send_yielded);
        }
        visit_forwarding_channels_out_of_line<without_lowest_bit(MASK)>(
            states, holding, channels_in_flight, remote, send_yielded);
    }
}

}  // namespace fabric_router::sender
