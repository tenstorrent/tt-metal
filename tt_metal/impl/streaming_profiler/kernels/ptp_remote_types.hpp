// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Constants and plain types of the remote link-stamping sequences (ptp_remote_impl.hpp), shared by relay_link_sync.cpp
// and any host-side bus. No device or host headers.

#pragma once

#include <cstdint>

namespace remote_ptp {

// The same queue, header row, TCAM row, label and destination as the resident port (link_sync.hpp).
constexpr uint32_t kQueue = 2;
constexpr uint32_t kHeaderRow = 3;
constexpr uint32_t kTcamRow = 63;
constexpr uint32_t kLabel = 0x15;
constexpr uint64_t kDestination = 0x0211'2233'4455ull;
constexpr uint32_t kNsPerRefclkTick = 20;

// A 64-bit PTP timer counter. Reading its low word latches its high word until the low word is read again, and the
// latch belongs to the tile, not to the reader, so another reader (the base firmware, a router) can move it between
// our two reads. read64 reads low, high, low, high and retries until both pairs agree.
struct Read64 {
    uint64_t value;
    uint32_t retries;
};

// restart_ptp_timer() of eth_ptp.hpp with a lead of lead_ticks instead of 20 us, because a host write is far slower
// than an ERISC store. Never waits forever: gives up after max_polls status reads or refclk reads.
struct Restart {
    uint64_t restart_at = 0;
    bool acked = false;
    bool tick_increment_late = false;
    bool time_late = false;
    bool landed = false;
    uint32_t status_polls = 0;
};
// The seconds and nanoseconds the restart loads, split as eth_ptp.hpp splits them (shift and subtract).

// TxHeaderRow<kQueue, kHeaderRow>::install/uninstall.

// RxStampRule<kTcamRow, kLabel>::install/uninstall with rx_tcam_match_destination(destination).

// txq_arm_in_frame / txq_disarm on kQueue, and the queue's stamp control word.

// eth_txq_is_busy and eth_send_packet_without_txq_busy_check on kQueue: sends `bytes` from L1 `addr` to the same
// address on the peer.
// How many 96-byte words TX queue `queue` has sent, as a running count (eth_ptp::txq_word_count). Queues 0 and 1 are
// the router's (the base firmware also sends its keepalives on queue 0).

// The RX timestamp FIFO.
struct FifoStatus {
    uint32_t entries;
    bool full, empty;
};
struct FifoLabel {
    uint32_t label;
    bool valid;
};

// The link frame of link_sync.hpp: a FrameStampSlot, the round, two pad words and awaiting_echo, 32 bytes.
constexpr uint32_t kFrameBytes = 32;
constexpr uint32_t kFrameWords = kFrameBytes / 4;
constexpr uint32_t kFrameRoundWord = 4;
constexpr uint32_t kFrameAwaitingEchoWord = 7;
// The egress stamp the MAC wrote into a received frame's slot.

// Register addresses the probe reports, from eth_ptp.hpp.

}  // namespace remote_ptp
