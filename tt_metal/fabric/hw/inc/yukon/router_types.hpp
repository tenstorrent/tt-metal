// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared types and L1 sizing for the Yukon fabric router. Compiled for both the device kernel and host gtests,
// so this header includes only <cstdint>/<array> and uses no std::optional or device intrinsics.

#include <array>
#include <cstdint>

namespace tt::tt_fabric::yukon {

constexpr uint32_t kNumDmaQueues = 8;
constexpr uint32_t kDmaQueueDepth = 8;
constexpr uint32_t kCommonQueueDepth = 200;
// Fabric max packet payload = min(default fabric packet payload, default NoC max packet). The Quasar NoC cmdbuf
// MAX_BYTES_IN_PACKET register is left at reset (0 = hardware max, one burst = NOC_MAX_BURST_WORDS (256) *
// NOC_WORD_BYTES (256) = 64 KiB; see quasar noc_parameters.h / noc_nonblocking_api_v2.h).
constexpr uint32_t kFabricDefaultPacketPayloadBytes = 4352;  // EDM default_packet_payload_size_bytes
constexpr uint32_t kQuasarNocDefaultMaxPacketBytes = 64 * 1024;
constexpr uint32_t kMaxChunkBytes = kFabricDefaultPacketPayloadBytes < kQuasarNocDefaultMaxPacketBytes
                                        ? kFabricDefaultPacketPayloadBytes
                                        : kQuasarNocDefaultMaxPacketBytes;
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

struct WorkerRecord {
    uint8_t noc_x;
    uint8_t noc_y;
    uint32_t txn_counter_base;
    uint16_t first_slot;
    uint8_t num_slots;
};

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
constexpr uint32_t remote_node_mask(uint32_t peer_mask, uint8_t local_node) { return peer_mask & ~(1u << local_node); }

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

// Largest slots-per-worker in {32,16,8,4,2,1} such that inbound + staging header storage
// (num_workers * slots * header_bytes * 2) fits in l1_bytes_available. Returns 0 if none fits or if
// num_workers or header_bytes is 0 (no valid sizing exists).
constexpr uint32_t pick_slots_per_worker(uint32_t l1_bytes_available, uint32_t num_workers, uint32_t header_bytes) {
    if (num_workers == 0 || header_bytes == 0) {
        return 0;
    }
    constexpr std::array<uint32_t, 6> kCandidates = {32, 16, 8, 4, 2, 1};
    for (uint32_t slots : kCandidates) {
        // 64-bit math so large inputs cannot wrap.
        const uint64_t needed = static_cast<uint64_t>(num_workers) * slots * header_bytes * 2;
        if (needed <= l1_bytes_available) {
            return slots;
        }
    }
    return 0;
}

}  // namespace tt::tt_fabric::yukon
