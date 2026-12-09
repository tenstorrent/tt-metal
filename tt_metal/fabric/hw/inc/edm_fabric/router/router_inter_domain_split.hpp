// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// An inter-domain router whose peer domain has smaller packets than this one: a packet with more payload than a peer
// slot holds goes out as several packets (pieces) of the peer's size, each into a slot of its own. Included by
// router_sender.hpp, after the remote progress and channel progress types.
//   - Pieces: a copy of the header, its payload size the piece's and its NoC address advanced by the bytes before it; a
//     fused write's atomic increment on the last piece only (the others are plain writes). A piece's header is written
//     in place over the end of the payload before it (already sent), so a piece is one Ethernet send; the packet's own
//     header is put back once all are sent.
//   - Splittable: unicast writes, fused with an atomic increment or not. Any other packet too large for a peer slot is
//     dropped and counted (InterDomainRouterControl::oversized_drops).
//   - Credits: the peer completes pieces, its counts per sender channel. A local slot is credited to its producer once
//     every piece of its packet completed; until then the producer leaves it alone, so its header still says how many
//     pieces it took.

namespace fabric_router::sender {

static_assert(
    !is_inter_domain_router ||
        [] {
            for (size_t ch = 0; ch < NUM_SENDER_CHANNELS; ch++) {
                if (is_sender_channel_serviced[ch] && is_vc_first_level_ack_enabled[vc_of_sender_channel(ch)]) {
                    return false;
                }
            }
            return true;
        }(),
    "an inter-domain router's peer is a VC2 receiver, which sends no first-level acks");

namespace split_send {

constexpr uint32_t header_size = sizeof(PACKET_HEADER_TYPE);
// The most payload one of this router's slots holds
constexpr uint32_t local_payload = channel_buffer_size - header_size;
static_assert(header_size % 16 == 0, "a piece's header is written at a 16 B boundary of its slot");

// This session's peer slot payload (set at connect); a packet with more is split
inline uint32_t peer_payload = local_payload;
// Whether any packet can be: the peer's slots hold less payload than this router's
inline bool active = false;

using tt::tt_fabric::NocSendType;

constexpr bool splittable(NocSendType type) {
    return type == NocSendType::NOC_UNICAST_WRITE || type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC;
}

// At connect: the peer's slot size (header included, as large as this router's header). Returns the most pieces a
// packet of this router's takes.
FORCE_INLINE uint32_t set_peer(uint32_t peer_slot_size) {
    peer_payload = peer_slot_size - header_size;
    active = peer_payload < local_payload;
    return active ? (local_payload + peer_payload - 1) / peer_payload : 1;
}

// The pieces of the packet in the slot at `slot_addr`: 1 unless it is split, 0 for one dropped
FORCE_INLINE uint32_t pieces_of(uint32_t slot_addr) {
    const auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(slot_addr);
    const uint32_t payload = header->payload_size_bytes;
    if (payload <= peer_payload) {
        return 1;
    }
    if (!splittable(header->noc_send_type)) {
        return 0;
    }
    return (payload + peer_payload - 1) / peer_payload;
}

// Sends the packet in the slot at `slot_addr`, `payload` bytes more than a peer slot holds, as pieces, each with its
// packets-received update. Precondition: the TX queue is free. Returns false (nothing sent) when the peer has fewer
// than its pieces' slots free, beyond the `min_free` - 1 a sender keeps (bubble flow control). A packet that can't be
// split is dropped, as sent.
__attribute__((noinline, cold)) bool send(
    uint32_t slot_addr, uint32_t payload, uint32_t min_free, PeerReceiverChannelProgress& remote) {
    auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(slot_addr);
    const NocSendType type = header->noc_send_type;
    if (!splittable(type)) {
        inter_domain_control()->oversized_drops++;
        return true;
    }
    const uint32_t pieces = (payload + peer_payload - 1) / peer_payload;
    if (!remote.has_room(pieces + min_free - 1)) {
        return false;
    }
    // unicast_write and unicast_seminc_fused share the write's address
    const uint64_t noc_address = header->command_fields.unicast_write.noc_address;
    header->payload_size_bytes = static_cast<uint16_t>(peer_payload);
    header->noc_send_type = NocSendType::NOC_UNICAST_WRITE;
    for (uint32_t i = 0; i < pieces; i++) {
        const uint32_t offset = i * peer_payload;
        const uint32_t piece_addr = slot_addr + offset;
        const bool last = i + 1 == pieces;
        if (i != 0) {
            auto* piece = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(piece_addr);
            const auto* first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
            for (uint32_t w = 0; w < header_size / sizeof(uint32_t); w++) {
                piece[w] = first[w];
            }
            auto* piece_header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(piece_addr);
            piece_header->command_fields.unicast_write.noc_address = noc_address + offset;
            if (last) {
                piece_header->payload_size_bytes = static_cast<uint16_t>(payload - offset);
                piece_header->noc_send_type = type;
            }
        } else if (last) {
            header->noc_send_type = type;
        }
        const uint32_t size = header_size + (last ? payload - offset : peer_payload);
        internal_::eth_send_packet_bytes_unsafe(sender_txq_id, piece_addr, remote.next_slot_addr(), size);
        remote.take_slot();
        while (internal_::eth_txq_is_busy(sender_txq_id)) {
        }
        // all VCs send into the peer's one VC2 receiver channel
        remote_update_ptr_val<RemoteReceiverChannel<0>::packets_received_stream, sender_txq_id>(1);
        while (internal_::eth_txq_is_busy(sender_txq_id)) {
        }
    }
    header->payload_size_bytes = static_cast<uint16_t>(payload);
    header->noc_send_type = type;
    return true;
}

// The packets a channel's `reported` piece completions (the peer's absolute count) complete, oldest first, from its
// `completed` + 1st of `sent`; their pieces taken into `pieces_completed` and their slots freed in `remote`.
__attribute__((noinline, cold)) uint32_t settle(
    uint32_t reported,
    uint32_t& pieces_completed,
    uint32_t in_flight,
    uint32_t next_slot_addr,
    uint32_t first_slot_addr,
    uint32_t last_slot_addr,
    PeerReceiverChannelProgress& remote) {
    const uint32_t back = in_flight * channel_buffer_size;
    uint32_t slot = next_slot_addr >= first_slot_addr + back
                        ? next_slot_addr - back
                        : next_slot_addr + (last_slot_addr + channel_buffer_size - first_slot_addr) - back;
    uint32_t available = reported - pieces_completed;
    uint32_t packets = 0;
    while (packets < in_flight) {
        const uint32_t pieces = pieces_of(slot);
        if (pieces > available) {
            break;
        }
        available -= pieces;
        pieces_completed += pieces;
        remote.add_free_slots(pieces);
        packets++;
        slot = slot == last_slot_addr ? first_slot_addr : slot + channel_buffer_size;
    }
    return packets;
}

// A channel's completions as packets (see settle), its peer slots freed in `remote`: one piece a packet unless this
// session splits.
FORCE_INLINE uint32_t take_completions(
    uint32_t reported,
    uint32_t& pieces_completed,
    uint32_t sent,
    uint32_t completed,
    uint32_t next_slot_addr,
    uint32_t first_slot_addr,
    uint32_t last_slot_addr,
    PeerReceiverChannelProgress& remote) {
    if (!active) {
        const uint32_t n = reported - pieces_completed;
        pieces_completed = reported;
        remote.add_free_slots(n);
        return n;
    }
    return settle(
        reported, pieces_completed, sent - completed, next_slot_addr, first_slot_addr, last_slot_addr, remote);
}

}  // namespace split_send

}  // namespace fabric_router::sender
