// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// TODO(saturn-mock): temporary TT-sim-only kludge. Shared by the host side of test_tt_fabric's saturn_mock mode
// (tt_fabric_test_saturn_mock.cpp) and its kernels (tt_fabric_saturn_mock_{producer,sender,receiver}.cpp). Goes away
// once test_tt_fabric runs on a real FabricConfig::FABRIC_ALL_TO_ALL with a persistent per-device DE router.
//
// Freestanding: no host or device API, only the config table layout both sides agree on and the payload pattern.
//
// The host writes one config table per kernel core into the core's L1. Every entry is kCfgWords uint32 words:
//   sender core:   header (kHdrWords) + one entry per traffic config the core sends
//   receiver core: header (kHdrWords) + one entry per traffic config that lands on the core
// A sender core runs its configs round-robin, one packet per config per turn (the producer computes the same order).
// A receiver core checks each config's packets in order, as the infra's receiver does (poll -> validate -> advance).

#include <cstdint>

#include "tt_fabric_test_pattern.hpp"

namespace tt::tt_fabric::fabric_tests::saturn_mock {

// Op of a traffic config (independent of NocSendType's numbering so the kernels need no fabric headers).
enum Op : uint32_t {
    kOpWrite = 0,    // unicast_write: payload -> ring slot
    kOpInline = 1,   // inline_write: one 32-bit value (the packet seed) -> ring slot
    kOpAtomic = 2,   // atomic_inc: semaphore += inc, no payload
    kOpFused = 3,    // fused_atomic_inc: payload -> ring slot, then semaphore += inc
    kOpScatter = 4,  // unicast_scatter_write: payload chunks -> places in the ring slot
};

inline constexpr bool op_has_payload(uint32_t op) { return op == kOpWrite || op == kOpFused || op == kOpScatter; }
inline constexpr bool op_has_semaphore(uint32_t op) { return op == kOpAtomic || op == kOpFused; }

inline constexpr uint32_t kMaxScatterChunks = 4;
// Ring slot stride of an inline write: one 16 B block per value.
inline constexpr uint32_t kInlineSlotBytes = 16;
// Slots and chunk places are 16 B aligned (NoC writes; NoC atomics only hit word 0 of a 16 B block).
inline constexpr uint32_t kSlotAlign = 16;

// Table header words.
inline constexpr uint32_t kHdrNumConfigs = 0;
inline constexpr uint32_t kHdrWords = 4;

// Config entry words.
inline constexpr uint32_t kCfgOp = 0;
inline constexpr uint32_t kCfgPeerMask = 1;      // sender: destination fabric nodes (bit n = node n)
inline constexpr uint32_t kCfgSelfNode = 2;      // sender: this core's fabric node
inline constexpr uint32_t kCfgDstNocX = 3;       // sender: receiver core NoC x (module-relative for multicast)
inline constexpr uint32_t kCfgDstNocY = 4;       // sender: receiver core NoC y
inline constexpr uint32_t kCfgRingBase = 5;      // receiver L1: packet p in slot p % ring_slots
inline constexpr uint32_t kCfgSlotStride = 6;    // bytes between slots
inline constexpr uint32_t kCfgPayloadBytes = 7;  // bytes per packet (payload ops)
inline constexpr uint32_t kCfgNumPackets = 8;
inline constexpr uint32_t kCfgSeed = 9;          // seed of packet 0; packet p + 1 uses prng_next(seed of p)
inline constexpr uint32_t kCfgSemAddr = 10;      // receiver L1, 16 B aligned (semaphore ops)
inline constexpr uint32_t kCfgAtomicInc = 11;    // increment per packet (semaphore ops)
inline constexpr uint32_t kCfgChunkCount = 12;   // scatter: 2..4 chunks
inline constexpr uint32_t kCfgChunkSize = 13;    // scatter: + i, chunk i's bytes in payload order
inline constexpr uint32_t kCfgChunkOffset = 17;  // scatter: + i, chunk i's byte offset in the slot
inline constexpr uint32_t kCfgRingSlots = 21;    // slots in the ring; == num_packets without flow control
// Flow control (the infra's enable_flow_control; 0 / unused without it). The sender starts with initial_credits and
// may send packet p once p < initial_credits + (fewest credits any receiver has returned). Each receiver returns
// credits by fabric atomic inc (Saturn path) to its own 16 B-aligned counter in the sender's L1, every batch packets
// and for the remainder when its config is done.
inline constexpr uint32_t kCfgCreditBase = 22;    // sender: L1 of receiver 0's counter (receiver i at + 16 i); 0 = off
inline constexpr uint32_t kCfgNumReceivers = 23;  // sender: counters to wait on
inline constexpr uint32_t kCfgInitialCredits = 24;  // sender: packets it may send before any credit returns
inline constexpr uint32_t kCfgCreditAddr = 25;      // receiver: its counter in the sender's L1; 0 = off
inline constexpr uint32_t kCfgCreditNocX = 26;      // receiver: sender core NoC x
inline constexpr uint32_t kCfgCreditNocY = 27;      // receiver: sender core NoC y
inline constexpr uint32_t kCfgCreditNode = 28;      // receiver: sender's fabric node
inline constexpr uint32_t kCfgCreditBatch = 29;     // receiver: credits returned per atomic
inline constexpr uint32_t kCfgRecvNode = 30;        // receiver: this core's fabric node
// Sender route (how the sender names its destinations; the peer mask above is what they are):
//   kRouteA2a   the a2a API to the peer mask (AllToAll)
//   kRouteLine  the linear (1D) API: unicast route_start hops along route_dir, or multicast route_range nodes from
//               route_start hops (route_dir is eth_chan_directions: E 0, W 1, N 2, S 3)
//   kRouteMesh  the mesh (2D) API: unicast to chip route_dst_dev, or one multicast per branch (MeshMcastRange packed
//               by pack_range)
inline constexpr uint32_t kCfgRouteKind = 31;
inline constexpr uint32_t kCfgRouteDir = 32;
inline constexpr uint32_t kCfgRouteStart = 33;
inline constexpr uint32_t kCfgRouteRange = 34;
inline constexpr uint32_t kCfgRouteUnicast = 35;
inline constexpr uint32_t kCfgRouteDstDev = 36;
inline constexpr uint32_t kCfgRouteNumBranches = 37;
inline constexpr uint32_t kCfgRouteBranch = 38;  // + i, branch i
inline constexpr uint32_t kMaxRouteBranches = 4;
inline constexpr uint32_t kCfgWords = 42;
static_assert(kCfgRouteBranch + kMaxRouteBranches == kCfgWords);

enum Route : uint32_t {
    kRouteA2a = 0,
    kRouteLine = 1,
    kRouteMesh = 2,
};

inline constexpr uint32_t pack_range(uint32_t e, uint32_t w, uint32_t n, uint32_t s) {
    return (e & 0xFF) | ((w & 0xFF) << 8) | ((n & 0xFF) << 16) | ((s & 0xFF) << 24);
}
static_assert(kCfgChunkOffset == kCfgChunkSize + kMaxScatterChunks);
static_assert(kCfgRingSlots == kCfgChunkOffset + kMaxScatterChunks);
inline constexpr uint32_t kCreditStride = 16;  // one counter per 16 B block (NoC atomics hit word 0 only)
inline constexpr uint32_t kMaxCreditReceivers = 8;

inline constexpr uint32_t table_bytes(uint32_t num_configs) { return (kHdrWords + num_configs * kCfgWords) * 4; }

// Receiver result words (at the receiver's result address).
inline constexpr uint32_t kResStatus = 0;      // kStatus*
inline constexpr uint32_t kResPackets = 1;     // packets checked, all configs
inline constexpr uint32_t kResFailConfig = 2;  // first failure: config index on this core
inline constexpr uint32_t kResFailPacket = 3;  //                packet index
inline constexpr uint32_t kResFailWord = 4;    //                word index in the slot (or 0xFFFFFFFF: semaphore)
inline constexpr uint32_t kResFailGot = 5;     //                value read
inline constexpr uint32_t kResFailWant = 6;    //                value expected
inline constexpr uint32_t kResWords = 8;
// Receiver abort word (host-written): non-zero makes the receiver stop waiting and report kStatusAborted.
inline constexpr uint32_t kAbortOffset = kResWords * 4;
inline constexpr uint32_t kResultRegionBytes = kAbortOffset + 16;

inline constexpr uint32_t kStatusRunning = 0;
inline constexpr uint32_t kStatusPass = 1;
inline constexpr uint32_t kStatusDataMismatch = 2;
inline constexpr uint32_t kStatusAborted = 3;

// Payload word i of a packet with seed s: s + i (the infra's SequentialDataPattern). Packet seeds chain through
// prng_next (tt_fabric_test_pattern.hpp), as the infra's receivers expect.
inline constexpr uint32_t payload_word(uint32_t seed, uint32_t i) { return seed + i; }

// Bytes [0, n) of a little-endian word (n in 1..4).
inline constexpr uint32_t low_bytes_mask(uint32_t n) { return n >= 4 ? 0xFFFFFFFFu : ((1u << (8 * n)) - 1u); }

}  // namespace tt::tt_fabric::fabric_tests::saturn_mock
