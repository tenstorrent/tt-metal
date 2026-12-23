// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The word an inter-domain router keeps of its progress into its peer's VC2 receiver channel (the device's
// PeerReceiverChannelProgress, router_inter_domain_peer.hpp): free slots in the low FREE_SLOTS_BITS, the next slot's
// address in SLOT_ADDR_UNIT_BITS units above. One rule for which receiver channels the word can hold, shared by the
// device helper and the host's preflight of a peer's record.
namespace tt::tt_fabric::inter_domain_peer {

constexpr uint32_t FREE_SLOTS_BITS = 16;
constexpr uint32_t SLOT_ADDR_UNIT_BITS = 4;
constexpr uint32_t ADDR_SHIFT = FREE_SLOTS_BITS - SLOT_ADDR_UNIT_BITS;
constexpr uint32_t SLOT_ADDR_UNIT_MASK = (1u << SLOT_ADDR_UNIT_BITS) - 1;

// A receiver channel of `num_slots` slots of `slot_bytes` from `first_slot_addr` that the word can hold: some slots,
// fewer than the free-slots field's address shift allows, an aligned base and slot stride (the peer's slots may differ
// from this router's), and a last slot whose address fits the address field. The last slot's address is computed in
// 64 bits, so no range wraps into a valid one.
constexpr bool encodable(uint32_t first_slot_addr, uint32_t num_slots, uint32_t slot_bytes) {
    if (num_slots == 0 || num_slots >= (1u << ADDR_SHIFT) || (first_slot_addr & SLOT_ADDR_UNIT_MASK) != 0 ||
        slot_bytes == 0 || (slot_bytes & SLOT_ADDR_UNIT_MASK) != 0) {
        return false;
    }
    const uint64_t last_slot_addr = uint64_t{first_slot_addr} + uint64_t{num_slots - 1} * slot_bytes;
    return (last_slot_addr >> SLOT_ADDR_UNIT_BITS) < (uint64_t{1} << (32 - FREE_SLOTS_BITS));
}

}  // namespace tt::tt_fabric::inter_domain_peer
