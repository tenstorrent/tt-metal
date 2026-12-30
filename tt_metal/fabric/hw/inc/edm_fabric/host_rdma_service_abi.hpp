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
// Source chips a chip counts transfers for, and the links a transfer uses toward one chip.
inline constexpr uint32_t MAX_TRANSFER_ROWS = 256;
inline constexpr uint32_t TRANSFER_LINKS = 2;
inline constexpr uint32_t QUEUE_DEPTH = 64;
// Most staging slots: each has a NoC transaction ID of its own, 1 to 15.
inline constexpr uint32_t WINDOW = 15;
inline constexpr uint32_t NOC_ALIGNMENT = 16;
inline constexpr uint32_t LAYOUT_ALIGNMENT = 64;

static_assert((QUEUE_DEPTH & (QUEUE_DEPTH - 1)) == 0);

// A core, as Blackhole's NOC_XY_ENCODING of its virtual coordinates.
constexpr uint16_t noc_core(uint32_t virtual_x, uint32_t virtual_y) {
    return static_cast<uint16_t>((virtual_y << 6) | virtual_x);
}

// What a write reads: `size` bytes at `addr` on `core` of the service's chip.
struct Source {
    uint32_t addr;
    uint16_t core;  // noc_core
    uint16_t pad;
    uint32_t size;
};
static_assert(sizeof(Source) == 12);

// Where the bytes go, and a 32-bit counter, both on chip `node`. `increment` is added to the counter once the write's
// last packet has landed. Of consecutive writes on one channel to one counter, the last can count for all, the others
// adding 0.
struct Target {
    uint32_t addr;
    uint32_t node;          // fabric_node
    uint16_t core;          // noc_core
    uint16_t counter_core;  // noc_core
    uint32_t counter_addr;
    uint32_t increment;
};
static_assert(sizeof(Target) == 20);

// A chip as a packet header names its destination (dst_start_node_id).
constexpr uint32_t fabric_node(uint16_t mesh_id, uint16_t dev_id) { return (uint32_t{mesh_id} << 16) | dev_id; }

struct Request {
    Source source;
    Target target;
};
static_assert(sizeof(Request) == 32);

struct Header {
    uint32_t terminate;
    uint32_t heartbeat;
    // staging_slots slots of staging_stride bytes from staging_addr, for one packet each, shared by all channels.
    uint32_t staging_addr;
    uint32_t staging_stride;
    uint32_t staging_slots;
    uint32_t max_payload;  // a packet's: fits a staging slot and every router's
    // DRAM core only: where the service keeps its copy of the chip's routing table, and a Tensix core to copy it from.
    uint32_t routing_table_addr;
    uint32_t routing_table_src_x;
    uint32_t routing_table_src_y;
    // Bit c: channels[c] is open. Set it after filling the entry and setting posted[c] to the low byte of its
    // `consumed`. Clear it once its posted requests are all consumed; it has closed when the router's connection word
    // says so. Close it before its router's link to another domain goes down, which resets the router's connections.
    uint32_t active_channels;
    // Byte c: how many requests have been posted on channel c, modulo 256. Write it once they are in the queue, and as
    // a single byte: other posters write the bytes beside it. (Not with noc_inline_dw_write, which on Blackhole always
    // writes four bytes to L1.)
    uint8_t posted[MAX_CHANNELS];
    uint32_t transfers_begun;  // for hosts: a client has posted transfers since the counters were cleared
    uint32_t pad[3];
};
static_assert(QUEUE_DEPTH < 256, "a posted byte tells every number of outstanding requests apart");
static_assert(MAX_CHANNELS % sizeof(uint32_t) == 0 && offsetof(Header, posted) % sizeof(uint32_t) == 0);
static_assert(sizeof(Header) == 64);
static_assert(MAX_CHANNELS <= 32);

// One host queue feeding one router channel.
struct ChannelEntry {
    uint32_t credits;
    uint32_t pad0[3];
    uint32_t consumed;
    uint32_t direction;  // the router's, as eth_chan_directions
    uint32_t router_x;
    uint32_t router_y;
    uint32_t slots_base;
    uint32_t num_slots;
    uint32_t slot_bytes;
    uint32_t free_slots_stream;
    uint32_t connection_semaphore_addr;
    uint32_t connection_info_addr;
    uint32_t producer_cursor_addr;
    uint32_t pad1;
    uint32_t cursor_scratch[4];
    uint32_t teardown;
    uint32_t pad2[11];
    Request queue[QUEUE_DEPTH];
};
static_assert(
    offsetof(ChannelEntry, credits) % NOC_ALIGNMENT == 0, "the router writes credits from a 16 B aligned source");
static_assert(offsetof(ChannelEntry, cursor_scratch) % NOC_ALIGNMENT == 0);
static_assert(sizeof(ChannelEntry) == 128 + QUEUE_DEPTH * sizeof(Request));
static_assert(sizeof(Header) % LAYOUT_ALIGNMENT == 0 && sizeof(ChannelEntry) % LAYOUT_ALIGNMENT == 0);

// One row per source domain, one counter per flow: what Target::counter_addr points at.
using CompletionRow = uint32_t[FLOWS_PER_DOMAIN];
// One row per source chip of the domain, one counter per link out of that chip toward this one: the transfer writes
// that left by it and have landed.
using TransferRow = uint32_t[TRANSFER_LINKS];

struct Layout {
    Header header;
    ChannelEntry channels[MAX_CHANNELS];
    CompletionRow completions[MAX_DOMAINS];
    TransferRow transfer_completions[MAX_TRANSFER_ROWS];
};
static_assert(offsetof(Layout, channels) % LAYOUT_ALIGNMENT == 0);
static_assert(offsetof(Layout, completions) % NOC_ALIGNMENT == 0);
static_assert(offsetof(Layout, transfer_completions) % NOC_ALIGNMENT == 0);

}  // namespace tt::tt_fabric::host_rdma::service_abi
