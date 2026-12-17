// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace erisc::datamover::handshake {

// The value each end of a link writes into its own scratch[0] and sends into the other end's local_value. An
// inter-domain link also requires the peer to echo its current attempt.
static constexpr uint32_t MAGIC_HANDSHAKE_VALUE = 0xAA;

// Data-Structure used for EDM to EDM Handshaking.
// The scratch buffer is sent to the peer and overwrites the first 16 bytes of their struct,
// populating neighbor_mesh_id and neighbor_device_id with the sender's identity.
struct handshake_info_t {
    uint32_t local_value;        // Bytes 0-3: Updated by remote with MAGIC_HANDSHAKE_VALUE
    uint16_t neighbor_mesh_id;   // Bytes 4-5: Peer's mesh_id (populated via scratch[1])
    uint8_t neighbor_device_id;  // Byte 6: Peer's device_id (populated via scratch[1])
    uint8_t padding0;            // Byte 7: Explicit padding for alignment
    uint32_t padding[2];         // Bytes 8-15: Ensures 16B alignment for scratch register
    uint32_t scratch[4];         // Bytes 16-31: Information that is sent to the peer
};
static_assert(sizeof(handshake_info_t) == 32, "handshake_info_t size is not 32 bytes");

// On the sender queue, scratch[2:3] carries the attempt and echo to the peer's padding[0:1].
// One connect per router. The initiator advertises its nonzero attempt until a peer replies. Both roles echo
// the latest peer attempt and wait for their own echo. Returns the peer attempt, or zero on cancellation.
// poll() services routing and checks cancellation, including termination. send() can block and return false.
template <typename Info, typename Send, typename Committed, typename Poll>
inline uint32_t exchange_attempts(
    Info* info, uint32_t attempt, bool initiator, Send send, Committed committed, Poll poll) {
    while (poll()) {
        const uint32_t peer = info->local_value == MAGIC_HANDSHAKE_VALUE ? info->padding[0] : 0;
        if (peer != 0 && info->padding[1] == attempt) {
            // Earlier writes on this queue, including the disconnect marker, may still be outstanding.
            if (committed() && info->padding[0] == peer && info->padding[1] == attempt) {
                return send(peer) ? peer : 0;
            }
        } else if ((initiator || peer != 0) && !send(peer)) {
            return 0;
        }
    }
    return 0;
}

// Zero denotes an absent flag, so each attempt uses a nonzero 16-bit encoding.
constexpr uint32_t flag_word(uint32_t echo, uint32_t own) { return (echo % 65535 + 1) | ((own % 65535 + 1) << 16); }

// Test the credit queue independently. An echo from a restarted peer can be superseded on the sender queue
// while the credits are in flight.
template <typename Info, typename Flag, typename Committed>
inline bool flag_landed(Info* info, Flag* flag, uint32_t attempt, uint32_t peer_attempt, Committed committed) {
    const uint32_t expected = flag_word(attempt, peer_attempt);
    return *flag == expected && committed() && *flag == expected && info->padding[0] == peer_attempt;
}

}  // namespace erisc::datamover::handshake
