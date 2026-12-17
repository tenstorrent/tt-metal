// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Contract between the host and the Tensor prefetcher DM that firmware keeps on every Quasar worker when
// TT_METAL_TENSOR_PREFETCHER_WORKER_DM is set. That DM never runs user kernels: the DM firmware sends it into
// a loop (tensor_prefetcher_worker_dm.h) that serves commands from a ring in its own tile's L1, at
// MEM_TENSOR_PREFETCHER_WORKER_BASE.
//
// Every word another agent reads or writes sits alone on a cache line, and the DM accesses the region only
// through the uncached L1 alias: host writes and NoC traffic do not snoop the data-movement caches.

#include <stdint.h>

namespace tt::tt_metal::tensor_prefetcher_worker {

// The DM firmware keeps for this, on every worker. The top one, so user kernels keep DM2..DM6 and the DFB
// firmware's per-kernel-DM tables, indexed from the first user DM, keep their indices.
inline constexpr uint32_t kWorkerDm = 7;

inline constexpr uint32_t kLineBytes = 64;

// Control block, one word per line.
// The service's state (ServiceState). Written by the DM.
inline constexpr uint32_t kStateOffset = 0 * kLineBytes;
// Commands written to the ring so far (monotonic). Written by whoever sends commands.
inline constexpr uint32_t kCmdWrOffset = 1 * kLineBytes;
// Commands the DM has finished (monotonic). A slot is free again once this passes it.
inline constexpr uint32_t kCmdRdOffset = 2 * kLineBytes;
// Non-zero asks the DM to stop taking commands and park, so its tile can be reset with no NoC read in flight.
inline constexpr uint32_t kTerminateOffset = 3 * kLineBytes;
inline constexpr uint32_t kControlBytes = 4 * kLineBytes;

inline constexpr uint32_t kCmdSlots = 16;
inline constexpr uint32_t kCmdSlotBytes = 64;
inline constexpr uint32_t kCmdRingOffset = kControlBytes;
constexpr uint32_t cmd_slot_offset(uint32_t count) { return kCmdRingOffset + (count % kCmdSlots) * kCmdSlotBytes; }

// Sender pages of the PrefetcherPipes this DM fills (DramSenderPlacement::ReceiverTile). A pipe's DRAM sender
// endpoint becomes, on each of its receivers' tiles, a one-receiver sender page at one address in this zone
// (DriscL1Arena hands the addresses out), so each tile's DM credits its own tile's receiver page.
inline constexpr uint32_t kSenderZoneOffset = kCmdRingOffset + kCmdSlots * kCmdSlotBytes;
// Eight pipes at once: a one-receiver, one-lane page is 144 B and starts on its own 64 B line (192 B).
inline constexpr uint32_t kSenderZoneBytes = 8 * 192;

inline constexpr uint32_t kRegionBytes = kSenderZoneOffset + kSenderZoneBytes;

// The dispatch engine keeps, for each such endpoint, a directory its coordinator kernel reads: a sender config page
// in the dispatch-engine format (remote_dfb_config_layout.h), for its receiver count and NoC XY table, with this
// word -- the write-cursor checkpoint, which no one reads on a sender page there -- holding the endpoint's sender
// page address on its receiver tiles. A request names the directory as its target config page.
inline constexpr uint32_t kDirectoryTilePageWord = 4;

// Magic values, so L1 left over from anything else reads as not running.
enum ServiceState : uint32_t {
    kServiceRunning = 0x7E5F0001,  // taking commands
    kServiceParked = 0x7E5F0002,   // saw the terminate word; no NoC read in flight, takes nothing more
};

enum Opcode : uint32_t {
    // Finished with no other effect. Lets the host check that the ring is served.
    kOpNop = 1,
    // Reads `bytes` from DRAM bank `bank_id` at `bank_offset` into this tile's L1 at `dst_l1`.
    kOpReadDram = 2,
    // Delivers `num_blocks` entries of `bytes` each through the PrefetcherPipe whose one-receiver sender page is at
    // `sender_page` in the zone above: block i from DRAM bank `bank_id` at `bank_offset + i * block_stride`. First
    // resizes the pipe to `bytes` entries when it carries another size. Waits on the receiver's acks for room, so
    // the command finishes once the last block is credited, not consumed.
    kOpPrefetch = 3,
    // Finishes once the receiver has acked everything the pipe whose sender page is at `sender_page` has
    // credited it, so nothing more lands in that page.
    kOpDrain = 4,
};

struct Command {
    uint32_t opcode = 0;
    uint32_t bank_id = 0;
    uint32_t bank_offset = 0;
    uint32_t bytes = 0;
    uint32_t dst_l1 = 0;
    uint32_t sender_page = 0;
    uint32_t num_blocks = 0;
    uint32_t block_stride = 0;
    uint32_t reserved[8] = {};
};
static_assert(sizeof(Command) == kCmdSlotBytes, "A command fills exactly one ring slot");

}  // namespace tt::tt_metal::tensor_prefetcher_worker
