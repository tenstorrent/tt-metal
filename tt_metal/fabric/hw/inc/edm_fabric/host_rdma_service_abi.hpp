// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

namespace tt::tt_fabric::host_rdma::service_abi {

inline constexpr uint32_t MAX_CHANNELS = 8;
// Source domains a chip counts completions for, its own included.
inline constexpr uint32_t MAX_DOMAINS = 36;
inline constexpr uint32_t FLOWS_PER_DOMAIN = 32;
inline constexpr uint32_t QUEUE_DEPTH = 64;
inline constexpr uint32_t WINDOW = 8;  // most staging slots, each a packet in flight on its own NoC transaction ID
inline constexpr uint32_t NOC_ALIGNMENT = 16;
inline constexpr uint32_t LAYOUT_ALIGNMENT = 64;

static_assert((QUEUE_DEPTH & (QUEUE_DEPTH - 1)) == 0);

// A core as a NoC address holds it: Blackhole's NOC_XY_ENCODING of its virtual coordinates, which are the same on both
// NoCs. The host encodes cores, so the service copies them into NoC registers and packet headers as they are.
constexpr uint32_t noc_core(uint32_t virtual_x, uint32_t virtual_y) { return (virtual_y << 6) | virtual_x; }
inline constexpr uint32_t NOC_CORE_BITS = 12;

// What a write reads: `size` bytes at `addr` on `core` of the service's chip. The source read needs only this part, so
// the service reads it first, as whole words.
struct Source {
    uint32_t addr;
    uint32_t core;  // noc_core
    uint32_t size;
};
static_assert(sizeof(Source) == 12);

// Where the bytes go: `addr` on `core` of chip `node`. Once the write's last packet has landed, `increment` is added to
// the 32-bit counter at `counter_addr` on `counter_core` of that chip (0: not counted). A client that posts several
// writes to one chip and counter sets it on the last of them to their count, and 0 on the rest: one flushed increment
// then covers them all.
struct Target {
    uint32_t addr;
    uint32_t node;                  // fabric_node
    uint32_t core : NOC_CORE_BITS;  // noc_core
    uint32_t counter_core : NOC_CORE_BITS;
    uint32_t increment : 32 - 2 * NOC_CORE_BITS;
    uint32_t counter_addr;
};
static_assert(sizeof(Target) == 16);
inline constexpr uint32_t MAX_INCREMENT = (1u << (32 - 2 * NOC_CORE_BITS)) - 1;

// A chip as a packet header names its destination (dst_start_node_id).
constexpr uint32_t fabric_node(uint16_t mesh_id, uint16_t dev_id) { return (uint32_t{mesh_id} << 16) | dev_id; }

struct Request {
    Source source;
    Target target;
    uint32_t pad;
};
static_assert(sizeof(Request) == 32);

struct Header {
    uint32_t terminate;
    uint32_t heartbeat;
    // Staging: staging_slots slots of staging_stride bytes from staging_addr, shared by every channel, one packet each.
    // The host sizes them to the core's L1 the control blocks leave.
    uint32_t staging_addr;
    uint32_t staging_stride;
    uint32_t staging_slots;
    // DRAM core only: where the service keeps its copy of the chip's routing table, and a Tensix core to copy it from.
    uint32_t routing_table_addr;
    uint32_t routing_table_src_x;
    uint32_t routing_table_src_y;
    // Bit c: channel entry c is open. The host fills the entry, and sets posted[c] to the low byte of its `consumed`,
    // before setting its bit, and clears the bit only once the entry's posted requests are all consumed.
    uint32_t active_channels;
    // Byte c: how many requests have been posted on channel c, modulo 256. The channel has work while the byte differs
    // from the low byte of its `consumed`, and as at most QUEUE_DEPTH requests are outstanding, the difference is their
    // exact number. The counts are bytes so that the service sees all channels' in two loads. A poster writes its own
    // channel's byte alone, with a one-byte write, once the requests it counts are in the queue: posters on different
    // channels share a word and do not coordinate, so none may read, change and write back the word. (On Blackhole
    // noc_inline_dw_write to L1 ignores its byte enables and always writes four bytes: a core posts with a one-byte
    // noc_async_write.)
    uint8_t posted[MAX_CHANNELS];
    uint32_t pad[5];
};
static_assert(QUEUE_DEPTH < 256, "a posted byte tells every number of outstanding requests apart");
static_assert(MAX_CHANNELS % sizeof(uint32_t) == 0 && offsetof(Header, posted) % sizeof(uint32_t) == 0);
static_assert(sizeof(Header) == 64);
static_assert(MAX_CHANNELS <= 32);

// One host queue feeding one router channel. Open while its bit in Header::active_channels is set.
struct Channel {
    uint32_t credits;
    uint32_t pad0[3];
    uint32_t pad3;
    uint32_t consumed;
    uint32_t max_payload;
    uint32_t router_x;
    uint32_t router_y;
    uint32_t slots_base;
    uint32_t num_slots;
    uint32_t slot_bytes;
    uint32_t free_slots_stream;
    uint32_t connection_semaphore_addr;
    uint32_t connection_info_addr;
    uint32_t producer_cursor_addr;
    uint32_t pad1[4];
    uint32_t cursor_scratch[4];
    uint32_t teardown;
    uint32_t pad2[7];
    Request queue[QUEUE_DEPTH];
};
static_assert(offsetof(Channel, credits) % NOC_ALIGNMENT == 0, "the router writes credits from a 16 B aligned source");
static_assert(offsetof(Channel, cursor_scratch) % NOC_ALIGNMENT == 0);
static_assert(sizeof(Channel) == 128 + QUEUE_DEPTH * sizeof(Request));
static_assert(sizeof(Header) % LAYOUT_ALIGNMENT == 0 && sizeof(Channel) % LAYOUT_ALIGNMENT == 0);

// One row per source domain, one 32-bit counter per flow. The last packet of a write atomically adds the request's
// increment to its flow's counter in its source domain's row.
using CompletionRow = uint32_t[FLOWS_PER_DOMAIN];

struct Layout {
    Header header;
    Channel channels[MAX_CHANNELS];
    CompletionRow completions[MAX_DOMAINS];
};
static_assert(offsetof(Layout, channels) % LAYOUT_ALIGNMENT == 0);
static_assert(offsetof(Layout, completions) % NOC_ALIGNMENT == 0);

}  // namespace tt::tt_fabric::host_rdma::service_abi
