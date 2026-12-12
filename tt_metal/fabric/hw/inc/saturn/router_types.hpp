// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared types and L1 sizing for the Saturn fabric router. Compiled for both the device kernel and host gtests,
// so this header includes only <cstdint>/<array> and uses no std::optional or device intrinsics.

#include <array>
#include <cstddef>
#include <cstdint>

namespace tt::tt_fabric::saturn {

constexpr uint32_t kNumDmaQueues = 8;
constexpr uint32_t kDmaQueueDepth = 8;
constexpr uint32_t kCommonQueueDepth = 200;
// Fabric max packet payload = min(default fabric packet payload, NoC max packet). Quasar firmware programs the
// write/read cmdbuf MAX_BYTES_IN_PACKET register to NOC_OVERLAY_MAX_BYTES_IN_PACKET (8 KiB; quasar
// noc/noc_parameters.h, noc_cmd_buf_common.h init_wr_cmd_buf / init_rd_cmd_buf). Mirrored here because this header
// is also built on host.
constexpr uint32_t kFabricDefaultPacketPayloadBytes = 4352;  // EDM default_packet_payload_size_bytes
constexpr uint32_t kQuasarNocMaxPacketBytes = 8 * 1024;
constexpr uint32_t kMaxChunkBytes = kFabricDefaultPacketPayloadBytes < kQuasarNocMaxPacketBytes
                                        ? kFabricDefaultPacketPayloadBytes
                                        : kQuasarNocMaxPacketBytes;
constexpr uint32_t kMaxScatterChunks = 4;
constexpr uint32_t kMaxModules = 8;
constexpr uint32_t kMaxClustersPerModule = 3;

// Static descriptor fields (Day-2 "DMA Programming"): every descriptor is dma_types = 1. There is one SWQ per DMA
// queue (1:1), and completion_sw = 0 is the router DM's SWQ selector.
constexpr uint8_t kDmaTypesValue = 1;
constexpr uint8_t kCompletionSwRouter = 0;

// Hardware DMA write descriptor. Packed because the two uint64_t addresses sit after a 4-byte bitfield word, which
// would otherwise be padded to 8-byte alignment (32 B total instead of 24 B).
struct __attribute__((packed)) FWWriteDMADescriptor {
    uint32_t cmd_idx : 8;
    uint32_t dma_types : 1;
    uint32_t end_data_in_desc : 1;
    uint32_t transfer_size : 19;
    uint32_t rsv : 3;
    uint64_t src_addr;
    uint64_t dest_addr;
    uint32_t target : 3;
    uint32_t reserved : 5;
    uint32_t completion_sw : 1;
    uint32_t reserved_hi : 22;
};
static_assert(sizeof(FWWriteDMADescriptor) == 24, "FWWriteDMADescriptor must be exactly 24 bytes");

// One sender (a worker DM) with a dedicated inbound queue at the router (owner decision R14). The router knows the
// sender only from which queue a request arrived on; this record holds where its credits and slot returns go.
struct WorkerRecord {
    uint8_t noc_x;
    uint8_t noc_y;
    uint32_t txn_counter_base;  // sender L1: MEM_FABRIC_TXN_COUNTERS_BASE(sender risc id)
    uint16_t first_slot;
    uint8_t num_slots;
    uint32_t free_slots_addr;  // sender L1: its SaturnWorkerConnectionL1::free_slots, bumped once per freed slot
};

// Static worker->router connection record, one per sender DM at MEM_T6_NEO_WORKER_CONN_BASE(risc id) in the worker's
// L1. The host fills the static fields and zeroes the rest before launch; the router NoC-atomic-increments free_slots,
// and the sender DM itself keeps published and uses header_staging.
struct SaturnWorkerConnectionL1 {
    uint32_t valid;  // kSaturnWorkerConnectionValid once filled
    uint16_t router_noc_x;
    uint16_t router_noc_y;
    uint32_t slot_base;        // router L1: this sender's first dedicated slot
    uint32_t num_slots;        // dedicated slots
    uint32_t free_slots;       // written by the router only (NoC atomic target: kept 16 B aligned)
    uint32_t slot_size;        // bytes per slot
    uint32_t publish_counter;  // router L1, 16 B aligned: incremented once per published header
    // Written by this sender DM only: headers it has published. Kept here rather than in a sender object so that every
    // publish path on the DM (the linear/pull APIs' sender and the header-less a2a API) shares one slot sequence.
    uint32_t published;
    uint32_t local_node;  // fabric node this core belongs to (its bit in a peer mask)
    // Logical shape the linear (1D) and mesh (2D) fabric APIs name destinations in (LogicalTopology,
    // route_translation.hpp). Nodes are numbered row-major: node = row * mesh_ew_dim + col. A line (1D) is
    // 1 x num_nodes. Host-filled, read-only on device.
    uint32_t num_nodes;    // fabric nodes in the system: peer-mask bits 0 .. num_nodes - 1
    uint16_t mesh_ew_dim;  // columns (east-west extent)
    uint16_t mesh_ns_dim;  // rows (north-south extent)
    uint32_t mesh_wrap;    // kWrapEastWest / kWrapNorthSouth: which axes wrap around (ring / torus)
    uint32_t reserved[4];
    // Staging for a request built by a header-less API (a2a): the SaturnPacketHeader is assembled here, NoC-written
    // into the router slot, and reusable once that write has landed.
    uint8_t header_staging[64];
};
static_assert(sizeof(SaturnWorkerConnectionL1) == 128, "must match MEM_T6_NEO_WORKER_CONN_STRIDE");
static_assert(offsetof(SaturnWorkerConnectionL1, free_slots) % 16 == 0, "TT-sim atomics need 16 B aligned targets");
static_assert(offsetof(SaturnWorkerConnectionL1, header_staging) % 16 == 0, "NoC source must be 16 B aligned");
static_assert(offsetof(SaturnWorkerConnectionL1, num_nodes) == 36, "topology words follow local_node");
static_assert(offsetof(SaturnWorkerConnectionL1, mesh_wrap) == 44, "topology words follow local_node");
// Router-side publish counters, one per sender, each on its own 16 B NoC word (TT-sim atomics need word 0).
constexpr uint32_t kPublishCounterStride = 16;
static_assert(kPublishCounterStride % 16 == 0, "TT-sim/hardware atomics only target word 0 of a 16 B block");
// Worker-side transaction counters (credit targets): one per 16 B, the same value as MEM_FABRIC_TXN_COUNTER_BYTES.
constexpr uint32_t kTxnCounterBytes = 16;
constexpr uint32_t txn_counter_addr(uint32_t txn_counter_base, uint32_t txn_id) {
    return txn_counter_base + txn_id * kTxnCounterBytes;
}
// Transaction ids per sender (size of its counter bank): MEM_FABRIC_MAX_TRANSACTION_IDS. The router rejects a counted
// request whose id is out of range rather than decrement past the bank.
constexpr uint32_t kMaxTransactionIds = 16;
constexpr uint32_t kSaturnWorkerConnectionValid = 0x59434F4E;  // "YCON"

// Inbound slots (all senders' dedicated queues together) the DE router kernel is built for; the host builder sizes
// per-sender queues to fit.
constexpr uint32_t kDeRouterMaxInboundSlots = 128;
// One inbound slot holds one 64 B SaturnPacketHeader.
constexpr uint32_t kInboundSlotBytes = 64;
// Most senders one DE router serves: a TT-sim module has at most 7 worker cores, each with up to 8 sender DMs.
constexpr uint32_t kMaxRouterWorkers = kMaxModules * 8;

// Peer masks name fabric nodes (bit i = node i). This maps each node to the DMA queue that reaches it (descriptor
// `target`) and to the address-table module used for BAR translation, and names the node this router runs on.
constexpr uint32_t kMaxFabricNodes = 32;

struct NodeRouteTable {
    uint8_t local_node;
    uint32_t valid_node_mask;
    uint8_t queue_of_node[kMaxFabricNodes];
    uint8_t module_of_node[kMaxFabricNodes];
};

// The peers the router sends to: the mask without the local node's bit. The local copy is the worker's include_self
// NoC write, never a router descriptor. Shared by the router (what it expands) and the worker (what it counts).
// A local_node outside the mask's range strips nothing (and is not undefined behaviour); callers validate it.
constexpr uint32_t remote_node_mask(uint32_t peer_mask, uint8_t local_node) {
    return local_node < kMaxFabricNodes ? peer_mask & ~(1u << local_node) : peer_mask;
}

struct RouterConfig {
    NodeRouteTable routes;
    uint8_t num_workers;
    uint8_t slots_per_worker;
    uint32_t inbound_base;
    uint32_t staging_base;
    uint32_t address_table_base;
    uint32_t status_base;
    bool common_queue_enabled;
    uint32_t max_chunk_bytes;
};

enum class RouterStatus : uint32_t {
    Ok = 0,
    SwqError = 1,
    BadPeerMask = 2,
    SpuriousCompletion = 3,
    BadOpcode = 4,
    ScatterTooManyChunks = 5,
    BadConfig = 6,  // RouterConfig exceeds the compiled router limits (e.g. inbound slots > MaxInboundSlots)
    BadTxnId = 7,   // a request that consumes a transaction id carries one >= kMaxTransactionIds
};

struct ErrorStatusBlock {
    volatile uint32_t halted;
    RouterStatus status;
    uint8_t queue;
    uint8_t dest_module;
    uint8_t worker;
    uint8_t txn_id;
    uint32_t detail;
};

// Largest slots-per-worker in {32,16,8,4,2,1} such that the per-slot router storage -- one inbound slot
// (inbound_slot_bytes) plus one staging entry (staging_entry_bytes) -- for every worker fits in l1_bytes_available:
// num_workers * slots * (inbound_slot_bytes + staging_entry_bytes) <= l1_bytes_available. Returns 0 if none fits or if
// num_workers is 0 or a slot costs 0 bytes (no valid sizing exists).
constexpr uint32_t pick_slots_per_worker(
    uint32_t l1_bytes_available, uint32_t num_workers, uint32_t inbound_slot_bytes, uint32_t staging_entry_bytes) {
    const uint64_t slot_bytes = static_cast<uint64_t>(inbound_slot_bytes) + staging_entry_bytes;
    if (num_workers == 0 || slot_bytes == 0) {
        return 0;
    }
    constexpr std::array<uint32_t, 6> kCandidates = {32, 16, 8, 4, 2, 1};
    for (uint32_t slots : kCandidates) {
        // 64-bit math so large inputs cannot wrap.
        const uint64_t needed = static_cast<uint64_t>(num_workers) * slots * slot_bytes;
        if (needed <= l1_bytes_available) {
            return slots;
        }
    }
    return 0;
}

}  // namespace tt::tt_fabric::saturn
