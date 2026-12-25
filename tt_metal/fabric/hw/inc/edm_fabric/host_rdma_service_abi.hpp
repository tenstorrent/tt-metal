// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

namespace tt::tt_fabric::host_rdma::service_abi {

inline constexpr uint32_t MAX_CHANNELS = 8;
// Domains a service writes into, and source domains a chip counts completions for (its own included in both).
inline constexpr uint32_t MAX_DOMAINS = 36;
inline constexpr uint32_t FLOWS_PER_DOMAIN = 32;
inline constexpr uint32_t QUEUE_DEPTH = 64;
inline constexpr uint32_t WINDOW = 8;  // packets in flight, each on its own NoC transaction ID (1..WINDOW)
inline constexpr uint32_t NOC_ALIGNMENT = 16;
inline constexpr uint32_t LAYOUT_ALIGNMENT = 64;

static_assert((QUEUE_DEPTH & (QUEUE_DEPTH - 1)) == 0);

struct Endpoint {
    uint32_t addr;
    uint16_t x;
    uint16_t y;
};
static_assert(sizeof(Endpoint) == 8);

struct Request {
    Endpoint src;
    Endpoint dst;
    uint32_t size;
    uint16_t dst_dev_id;
    uint16_t dst_mesh_id;
    uint8_t domain;  // entry in Layout::domains
    uint8_t pad0;
    uint16_t flow;
    uint32_t pad[9];
};
static_assert(sizeof(Request) == 64);

struct Header {
    uint32_t terminate;
    uint32_t heartbeat;
    // The staging buffer: every direction's packets, header and payload, staged in one byte ring and released in the
    // order they were sent. It is the core's L1 the control blocks leave.
    uint32_t staging_addr;
    uint32_t staging_bytes;
    // DRAM core only: where the service keeps its copy of the chip's routing table, and a Tensix core to copy it from.
    uint32_t routing_table_addr;
    uint32_t routing_table_src_x;
    uint32_t routing_table_src_y;
    uint32_t pad[9];
};
static_assert(sizeof(Header) == 64);

// Where writes into a domain count their completions: the row the destination domain gave this one, at the same
// core and address on every chip of that domain. Written by the host before a request names it.
struct Domain {
    uint32_t completion_row_addr;
    uint16_t completion_x;
    uint16_t completion_y;
    uint32_t pad[2];
};
static_assert(sizeof(Domain) == 16);

// Written by the host with `active` 0, then activated. The host deactivates it only once `consumed` == `produced`.
struct Channel {
    uint32_t credits;
    uint32_t pad0[3];
    uint32_t active;
    uint32_t produced;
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
    uint32_t pad1[3];
    uint32_t cursor_scratch[4];
    uint32_t teardown;
    uint32_t pad2[7];
    Request queue[QUEUE_DEPTH];
};
static_assert(offsetof(Channel, credits) % NOC_ALIGNMENT == 0, "the router writes credits from a 16 B aligned source");
static_assert(offsetof(Channel, cursor_scratch) % NOC_ALIGNMENT == 0);
static_assert(sizeof(Channel) == 128 + QUEUE_DEPTH * sizeof(Request));
static_assert(sizeof(Header) % LAYOUT_ALIGNMENT == 0 && sizeof(Channel) % LAYOUT_ALIGNMENT == 0);

// One row per source domain, one 32-bit counter per flow. The last packet of every write atomically adds one to its
// flow's counter in its source domain's row.
using CompletionRow = uint32_t[FLOWS_PER_DOMAIN];

struct Layout {
    Header header;
    Domain domains[MAX_DOMAINS];
    Channel channels[MAX_CHANNELS];
    CompletionRow completions[MAX_DOMAINS];
};
static_assert(offsetof(Layout, channels) % LAYOUT_ALIGNMENT == 0);
static_assert(offsetof(Layout, completions) % NOC_ALIGNMENT == 0);

}  // namespace tt::tt_fabric::host_rdma::service_abi
