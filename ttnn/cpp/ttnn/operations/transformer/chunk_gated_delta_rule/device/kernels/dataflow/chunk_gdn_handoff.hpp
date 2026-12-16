// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Constants of the fused chunk_gdn producer -> receiver hand-off that host factories and device kernels must
// agree on. Plain constexpr only: this header is compiled into the host library (the program factories) and
// JIT-compiled into the GDN kernels.
// Protocol specification: chunk_gdn_handoff_protocol.md, two directories up.
namespace gdn_handoff {

// The WY-inverse quadrant masks the prep reader builds once, in the mask buffer.
constexpr uint32_t kMaskTiles = 3;

// The fused program's sync words, in the dl hand-off region behind its NBUF dl entries: tile kSyncCreditTile holds
// the producers' credit words credit[h][slot], tile kSyncFlagTile the receivers' VALID flags valid[slot] (a producer's
// own copies are the payload of its remote sets), tile kSyncCanaryTile the canaries (handoff_checks only).
constexpr uint32_t kSyncCreditTile = 0;
constexpr uint32_t kSyncFlagTile = 1;
constexpr uint32_t kSyncCanaryTile = 2;
constexpr uint32_t kSyncTiles = 2;  // + the canary tile with handoff_checks

// Debug trace (handoff_checks + watcher): one word per protocol step in the watcher's ring buffer, stage:4 | chunk:12 |
// slot:4 | value:12, so a hang dump shows the last steps of each core. Stages 14 / 15 are the bounded-wait timeouts
// (C9).
enum HandoffTraceStage : uint32_t {
    kTxCreditSeen = 1,
    kTxBarrierDone = 2,
    kTxValidSent = 3,
    kRxIssued = 4,
    kRxValidSeen = 5,
    kTxCreditTimeout = 14,
    kRxValidTimeout = 15,
};
constexpr uint32_t handoff_trace_word(uint32_t stage, uint32_t chunk, uint32_t slot, uint32_t value) {
    return (stage << 28) | ((chunk & 0xFFFu) << 16) | ((slot & 0xFu) << 12) | (value & 0xFFFu);
}
// Polls before a hand-off wait is declared dead (C9): ~0.2 s on the RISC, >1000x the longest legitimate wait.
constexpr uint32_t kHandoffSpinLimit = 10000000;

// Fault injection (ChunkGdnFusedProgramConfig::handoff_fault, handoff_checks builds only): one deliberate breach of
// the protocol per value, so the fault test can prove the named check fires. The kernels see it as the
// GDN_HANDOFF_FAULT define; release kernels never compile it.
enum HandoffFault : uint32_t {
    kFaultNone = 0,
    kFaultDoubleCredit = 1,  // the receiver credits chunk 0 twice               -> C1/C2 on its owner, or C4/C9 on
                             //                                                     the other receiver (early send)
    kFaultWrongCanary = 2,   // the producer writes c + 1 as chunk c's canary    -> C8 on the receiver
    kFaultShortPush = 3,     // the receiver pushes chunk 1's nkd one tile short -> C3 at the slot's next push
    kFaultWrongOwner = 4,    // the receiver credits chunk 1 to the producer after its owner -> C9 on both sides
    kFaultNoCredit = 5,      // the receiver never credits chunk 3               -> C9 on both sides
    kFaultCount = 6,
};

}  // namespace gdn_handoff
