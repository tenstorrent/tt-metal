// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace fabric_router::sender {

// An inter-domain router's peer: its VC2 receiver channel, from the metadata the two ends exchange at connect
// (router_inter_domain.hpp). Every VC sends into it, so the two ends of a cable need not share an L1 layout.
struct PeerReceiverChannel {
    uint32_t first_slot_addr;
    uint32_t last_slot_addr;
    uint32_t num_slots;
};
inline PeerReceiverChannel peer_receiver_channel;

}  // namespace fabric_router::sender
