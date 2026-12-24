// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace fabric_router::sender {

// RemoteReceiverChannelProgress's word: free slots in the low 16 bits, the next slot's address / 16 above
namespace peer_progress {
constexpr uint32_t FREE_SLOTS_BITS = 16;
constexpr uint32_t SLOT_ADDR_UNIT_BITS = 4;
constexpr uint32_t ADDR_SHIFT = FREE_SLOTS_BITS - SLOT_ADDR_UNIT_BITS;
constexpr uint32_t SLOT_ADDR_UNIT_MASK = (1u << SLOT_ADDR_UNIT_BITS) - 1;
constexpr uint32_t encode(uint32_t free_slots, uint32_t slot_addr) {
    return (slot_addr >> SLOT_ADDR_UNIT_BITS) << FREE_SLOTS_BITS | free_slots;
}
static_assert((channel_buffer_size & SLOT_ADDR_UNIT_MASK) == 0);
}  // namespace peer_progress

// An inter-domain router's progress into its peer's VC2 receiver channel: RemoteReceiverChannelProgress's one word, but
// for a channel known only at connect (router_inter_domain.hpp), from the metadata the two ends exchange. Every VC
// sends into it, so the two ends of a cable need not share an L1 layout, nor a slot size: the peer's slots may be
// smaller or larger than this router's (router_inter_domain_sender.hpp splits a packet too large for one). Other
// routers keep the compile-time one.
class PeerReceiverChannelProgress {
public:
    // A receiver channel the word can hold
    static constexpr bool encodable(uint32_t first_slot_addr, uint32_t num_slots, uint32_t slot_size) {
        const uint32_t last_slot_addr = first_slot_addr + (num_slots - 1) * slot_size;
        return num_slots != 0 && num_slots < (1u << peer_progress::ADDR_SHIFT) && slot_size != 0 &&
               (slot_size & peer_progress::SLOT_ADDR_UNIT_MASK) == 0 &&
               (first_slot_addr & peer_progress::SLOT_ADDR_UNIT_MASK) == 0 &&
               (last_slot_addr >> peer_progress::SLOT_ADDR_UNIT_BITS) < (1u << (32 - peer_progress::FREE_SLOTS_BITS));
    }

    // At connect: the peer's receiver channel, for this session's progress (encodable)
    static void set_peer(uint32_t first_slot_addr, uint32_t num_slots, uint32_t slot_size) {
        const uint32_t last_slot_word = peer_progress::encode(0, first_slot_addr + (num_slots - 1) * slot_size);
        peer = {
            .start_word = peer_progress::encode(num_slots, first_slot_addr),
            .last_slot_word = last_slot_word,
            .advance_add = peer_progress::encode(0, slot_size) - 1,
            .wrap_add = peer_progress::encode(0, first_slot_addr) - last_slot_word - 1,  // mod 2^32
            .num_slots = num_slots};
    }

    static FORCE_INLINE PeerReceiverChannelProgress start() { return PeerReceiverChannelProgress(peer.start_word); }

    FORCE_INLINE bool has_room(uint32_t n) const { return free_slots() >= n; }
    // Whether `bytes` fit the free slots beyond `reserved` of them, `slot_payload` bytes a slot
    FORCE_INLINE bool has_room_for(uint32_t bytes, uint32_t slot_payload, uint32_t reserved) const {
        const uint32_t free = free_slots();
        return free > reserved && (free - reserved) * slot_payload >= bytes;
    }
    FORCE_INLINE uint32_t next_slot_addr() const { return word >> peer_progress::ADDR_SHIFT; }
    FORCE_INLINE void take_slot() {
        ASSERT(has_room(1));
        word += word >= peer.last_slot_word ? peer.wrap_add : peer.advance_add;
    }
    FORCE_INLINE void add_free_slots(uint32_t n) {
        ASSERT(free_slots() + n <= peer.num_slots);
        word += n;
    }
    FORCE_INLINE bool operator!=(const PeerReceiverChannelProgress& other) const { return word != other.word; }
    FORCE_INLINE uint32_t raw_word() const { return word; }

private:
    struct Peer {
        uint32_t start_word;
        uint32_t last_slot_word;
        uint32_t advance_add;
        uint32_t wrap_add;
        uint32_t num_slots;
    };
    static inline Peer peer{};

    explicit PeerReceiverChannelProgress(uint32_t w) : word(w) {}
    FORCE_INLINE uint32_t free_slots() const { return word & ((1u << peer_progress::FREE_SLOTS_BITS) - 1); }

    uint32_t word;
};

}  // namespace fabric_router::sender
