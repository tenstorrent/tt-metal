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
//   - Credits: the peer completes pieces, its counts per sender channel. A packet completes once all its pieces have,
//     oldest first. Its piece count is noted at send, by the channel's count of packets sent over the link (the
//     channel's piece ledger), not read back from its slot: a splitting router (scenario 3) credits a packet relayed to
//     its aux router as it leaves, so a slot can be refilled while an older packet's pieces are still in flight, and
//     the in-flight packets need not be the slots just behind the next one.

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

// A channel's piece ledger: an entry per packet in flight over the link, by the channel's link-sent count (a power of
// two at least its slot count: a channel never has more packets in flight than slots, as its producer is credited no
// more slots than completed and relayed packets). An entry holds the packet's pieces - 1: 0 (as reset) for a packet
// sent whole, 0xFFFF for one dropped (no pieces). Only split and dropped packets write theirs.
constexpr uint32_t ledger_size(uint32_t num_slots) {
    uint32_t n = 1;
    while (n < num_slots) {
        n <<= 1;
    }
    return n;
}
template <size_t CH>
constexpr uint32_t ledger_slots = is_inter_domain_router ? ledger_size(SenderChannel<CH>::num_slots) : 1;
template <size_t CH>
inline uint16_t piece_ledger[ledger_slots<CH>] = {};

constexpr uint16_t dropped = 0xFFFF;

struct Ledger {
    uint16_t* entries;
    uint32_t mask;

    FORCE_INLINE uint16_t& operator[](uint32_t sent_count) const { return entries[sent_count & mask]; }
};
template <size_t CH>
constexpr Ledger ledger_of() {
    if constexpr (is_inter_domain_router) {
        return {piece_ledger<CH>, ledger_slots<CH> - 1};
    } else {
        return {nullptr, 0};
    }
}

// Every packet sent whole: at a reset, with nothing in flight
FORCE_INLINE void clear(const Ledger& ledger) {
    for (uint32_t i = 0; i <= ledger.mask; i++) {
        ledger.entries[i] = 0;
    }
}

// Sends the packet in the slot at `slot_addr`, `payload` bytes more than a peer slot holds, as pieces, each with its
// packets-received update, and notes its pieces in `entry` (its ledger entry). Precondition: the TX queue is free.
// Returns false (nothing sent) when the peer has fewer than its pieces' slots free, beyond the `min_free` - 1 a sender
// keeps (bubble flow control). A packet that can't be split is dropped, as sent.
__attribute__((noinline, cold)) bool send(
    uint32_t slot_addr, uint32_t payload, uint32_t min_free, PeerReceiverChannelProgress& remote, uint16_t& entry) {
    auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(slot_addr);
    const NocSendType type = header->noc_send_type;
    if (!splittable(type)) {
        inter_domain_control()->oversized_drops++;
        entry = dropped;
        return true;
    }
    const uint32_t pieces = (payload + peer_payload - 1) / peer_payload;
    if (!remote.has_room(pieces + min_free - 1)) {
        return false;
    }
    entry = static_cast<uint16_t>(pieces - 1);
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

// The packets a channel's `reported` piece completions (the peer's absolute count) complete, oldest first, from the
// `completed`-th of `in_flight`; their pieces taken into `pieces_completed`, their ledger entries reset and their peer
// slots freed in `remote`.
__attribute__((noinline, cold)) uint32_t settle(
    uint32_t reported,
    uint32_t& pieces_completed,
    uint32_t completed,
    uint32_t in_flight,
    const Ledger& ledger,
    PeerReceiverChannelProgress& remote) {
    ASSERT(in_flight <= ledger.mask + 1);
    uint32_t available = reported - pieces_completed;
    uint32_t packets = 0;
    while (packets < in_flight) {
        uint16_t& entry = ledger[completed + packets];
        const uint32_t pieces = static_cast<uint16_t>(entry + 1);
        if (pieces > available) {
            break;
        }
        entry = 0;
        available -= pieces;
        pieces_completed += pieces;
        remote.add_free_slots(pieces);
        packets++;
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
    const Ledger& ledger,
    PeerReceiverChannelProgress& remote) {
    if (!active) {
        const uint32_t n = reported - pieces_completed;
        pieces_completed = reported;
        remote.add_free_slots(n);
        return n;
    }
    return settle(reported, pieces_completed, completed, sent - completed, ledger, remote);
}

}  // namespace split_send

}  // namespace fabric_router::sender
