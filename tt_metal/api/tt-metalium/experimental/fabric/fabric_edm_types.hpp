// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_fabric {

// An ethernet channel of a chip, and a routing plane (the fabric's names for both, on host and device)
using chan_id_t = std::uint8_t;
using routing_plane_id_t = std::uint8_t;

// The space a fabric client reserves for its connection to the fabric (an op's packet-header circular buffer pages)
static constexpr std::uint32_t CLIENT_INTERFACE_SIZE = 3280;

// The fabric's routing limits: chips a mesh and meshes the routing tables address
static constexpr std::uint32_t MAX_MESH_SIZE = 256;
static constexpr std::uint32_t MAX_NUM_MESHES = 1024;

// Magic values for ethernet channel directions
enum eth_chan_magic_values : std::uint8_t {
    INVALID_DIRECTION = 0xDD,
    INVALID_ROUTING_TABLE_ENTRY = 0xFF,
};

// Ethernet channel directions
enum eth_chan_directions : std::uint8_t {
    EAST = 0,
    WEST = 1,
    NORTH = 2,
    SOUTH = 3,
    Z = 4,
    COUNT = 5,
};

enum class Topology { NeighborExchange = 0, Linear = 1, Ring = 2, Mesh = 3, Torus = 4 };

// Topology classification utilities
constexpr bool is_2D_topology(Topology topology) { return topology == Topology::Mesh || topology == Topology::Torus; }

constexpr bool is_ring_or_torus(Topology topology) { return topology == Topology::Ring || topology == Topology::Torus; }

struct WorkerXY {
    uint16_t x;
    uint16_t y;

    constexpr WorkerXY() : x(0), y(0) {}

    constexpr WorkerXY(uint16_t x, uint16_t y) : x(x), y(y) {}

    constexpr uint32_t to_uint32() const { return (y << 16) | x; }
    static constexpr WorkerXY from_uint32(uint32_t v) { return WorkerXY(v & 0xFFFF, (v >> 16) & 0xFFFF); }

    constexpr bool operator==(const WorkerXY& rhs) const { return x == rhs.x && y == rhs.y; }
    constexpr bool operator!=(const WorkerXY& rhs) const { return !(*this == rhs); }
};

struct coord_t {
    coord_t(uint32_t x, uint32_t y) : x(x), y(y) {}
    uint32_t x;
    uint32_t y;
};

enum SendStatus : uint8_t {
    // Indicates that the sender was able to send the payload
    // but was not able to send the channel_sync_t at the end of the
    // buffer
    //
    // This enum should only ever be returned if we are sending less than
    // a full packet/buffer of data AND when we are trying to send the
    // channel_sync_t at the end of the buffer (which must be as a separate
    // command) but the eth_tx_cmd_q is busy for that second message
    //
    // Receiving this value indicates we
    // MUST:
    // - Eventually send the channel_sync_t before advancing to the next buffer
    // MUST NOT:
    // - Advance to the next buffer index
    // - Forward the other sender channel's data (if it has any)
    SENT_PAYLOAD_ONLY,

    // Indicates both the payload and the channel sync were sent successfully
    SENT_PAYLOAD_AND_SYNC,

    // Indicates no data was sent because the eth_tx_cmd_q was busy
    NOT_SENT,

    ERROR,
};

struct EDMChannelWorkerLocationInfo {
    uint32_t worker_semaphore_address{};
    uint32_t align_pad_0{};  // Padding added for safe reading over noc
    uint32_t align_pad_1{};
    uint32_t align_pad_2{};

    uint32_t worker_teardown_semaphore_address{};
    uint32_t align_pad_3{};  // Padding added for safe reading over noc
    uint32_t align_pad_4{};
    uint32_t align_pad_5{};

    WorkerXY worker_xy{0, 0};
    uint32_t align_pad_6{};  // Padding added for safe reading over noc
    uint32_t align_pad_7{};
    uint32_t align_pad_8{};

    uint32_t edm_read_counter = 0;
    uint32_t align_pad_9{};  // Padding added for safe reading over noc
    uint32_t align_pad_10{};
    uint32_t align_pad_11{};
};

static_assert(sizeof(EDMChannelWorkerLocationInfo) <= 64);

// Producer-owned cursor state for one sender channel, persisted in the *receiver's* L1
// (router or mux) across connection open/close. The receiver only zeroes this at
// bring-up; it never reads or writes it afterwards. The handoff is producer ->
// producer, with the receiver's L1 acting only as the letterbox.
//
// write_index is persisted rather than re-derived as `write_counter % num_buffers`,
// because that derivation is only correct when num_buffers divides 2^32.
struct SenderChannelProducerCursor {
    uint32_t write_counter{};
    uint32_t write_index{};
    uint32_t align_pad_0{};
    uint32_t align_pad_1{};
};

static_assert(sizeof(SenderChannelProducerCursor) == 16);

}  // namespace tt::tt_fabric
