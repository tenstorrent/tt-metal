// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace erisc::datamover::handshake {

// The value each end of a link writes into its own scratch[0] and sends into the other end's local_value. An
// inter-domain link also checks the connection ID shared by the two peers.
static constexpr uint32_t MAGIC_HANDSHAKE_VALUE = 0xAA;

// Data-Structure used for EDM to EDM Handshaking.
// The scratch buffer is sent to the peer and overwrites the first 16 bytes of their struct,
// populating neighbor_mesh_id and neighbor_device_id with the sender's identity.
struct handshake_info_t {
    uint32_t local_value;        // Bytes 0-3: Updated by remote with MAGIC_HANDSHAKE_VALUE
    uint16_t neighbor_mesh_id;   // Bytes 4-5: Peer's mesh_id (populated via scratch[1])
    uint8_t neighbor_device_id;  // Byte 6: Peer's device_id (populated via scratch[1])
    uint8_t padding0;            // Byte 7: Explicit padding for alignment
    uint32_t padding[2];         // Bytes 8-15: Inter-domain connection ID and reserved word
    uint32_t scratch[4];         // Bytes 16-31: Information that is sent to the peer
};
static_assert(sizeof(handshake_info_t) == 32, "handshake_info_t size is not 32 bytes");

// Tests the live sender-queue mailbox for the nonzero ID shared by the peers.
template <typename Info>
inline bool has_connection_id(const Info* info, uint32_t connection_id) {
    return connection_id != 0 && info->local_value == MAGIC_HANDSHAKE_VALUE && info->padding[0] == connection_id;
}

// Both ends put the shared nonzero connection ID in scratch[2], which lands in the peer's padding[0].
// The initiator retries after retry_polls polls until it sees the reply. The responder sends once after receiving
// the ID. committed() checks the sender RX queue. poll() services routing and returns false on cancellation
// or termination. send() can block and returns false on cancellation. One exchange per router.
template <typename Info, typename Send, typename Committed, typename Poll>
inline bool exchange_connection_id(
    Info* info, uint32_t connection_id, bool initiator, uint32_t retry_polls, Send send, Committed committed, Poll poll) {
    if (connection_id == 0) {
        return false;
    }
    uint32_t polls_before_retry = 0;
    while (poll()) {
        if (has_connection_id(info, connection_id)) {
            // Earlier writes on this queue, including the disconnect marker, may still be outstanding.
            if (committed() && has_connection_id(info, connection_id)) {
                return initiator || send();
            }
        } else if (initiator && polls_before_retry == 0) {
            if (!send()) {
                return false;
            }
            polls_before_retry = retry_polls;
        } else if (polls_before_retry != 0) {
            --polls_before_retry;
        }
    }
    return false;
}

// Checks that the nonzero connection ID arrived on the credit queue and that its earlier writes have committed.
// The sender mailbox must still match when this independent queue passes its check.
template <typename Info, typename Flag, typename Committed>
inline bool flag_landed(Info* info, Flag* flag, uint32_t connection_id, Committed committed) {
    return connection_id != 0 && *flag == connection_id && committed() && *flag == connection_id &&
           has_connection_id(info, connection_id);
}

}  // namespace erisc::datamover::handshake
