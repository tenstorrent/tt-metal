// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// fabric_msgs.h
//
// The fabric's host<->device L1 layouts: router telemetry, router state and command, the inter-domain router control
// block, the routing tables and fabric connection tables every fabric client core holds, and the fabric mux's shared
// blocks. The device includes this file and uses the structs as they are; the host never does: it reads and writes
// these blocks through the HAL's fabric_msgs factory (tt::tt_fabric::fabric_msgs, generated from this file).
//
// This file is fed to tt_metal/llrt/hal/codegen/codegen.sh, so only a subset of C++ can be used:
// - Structs can only have scalars, structs, and 1-d array fields; array sizes are literals or constants defined here.
// - Constants and enums are copied to the tt::tt_fabric::fabric_msgs namespace.
// - #if... always evaluates to the false branch for the generator: layout checks and device-only declarations go
//   inside `#if` blocks, which the compilers still see.
//
// The structs are in the global namespace (like dev_msgs.h); fabric device code names them through tt::tt_fabric
// (hostdev/fabric_common.h).

#pragma once

#include <cstdint>

#if !defined(HAL_CODEGEN_SKIPS_THIS)
#include <cstddef>
#endif

enum class RouterState : uint32_t { INITIALIZING = 0, RUNNING = 1, PAUSED = 2, DRAINING = 3, RETRAINING = 4 };

enum class FabricArch : uint8_t { WORMHOLE_B0 = 0, BLACKHOLE = 1, QUASAR = 2, STATIC_ONLY = 3 };

static constexpr uint32_t FABRIC_TELEMETRY_VERSION = 2;

// TODO: this V2 needs to be deleted.
//       Just for avoiding conflicts.
struct RiscTimestampV2 {
    union {
        uint64_t full;
        struct {
            uint32_t lo;
            uint32_t hi;
        };
    };
};

// Bitmask of dynamic stats present in DynamicInfo.
enum DynamicStatistics : uint8_t {
    NONE = 0x00,
    ROUTER_STATE = 0x01,
    BANDWIDTH = 0x02,
    HEARTBEAT_TX = 0x04,
    HEARTBEAT_RX = 0x08,
    STAT_COUNT = 4
};

// Bandwidth telemetry values intended for software delta sampling.
// All counters are free-running 64-bit and may wrap; software should compute deltas between samples.
struct BandwidthTelemetry {
    // Accumulated active cycles across router inner loops where work was performed.
    RiscTimestampV2 elapsed_active_cycles;
    // Accumulated cycles across all inner loops (active + idle).
    RiscTimestampV2 elapsed_cycles;
    uint64_t num_words_sent;
    uint64_t num_packets_sent;
};

struct EriscDynamicEntry {
    RouterState router_state;
    // TX heartbeat: incremented when all sender queues are empty, or a packet was sent over Ethernet.
    RiscTimestampV2 tx_heartbeat;
    // RX heartbeat: incremented when receiver queues are empty, or a packet was forwarded from receiver to NoC/local.
    RiscTimestampV2 rx_heartbeat;
};

struct DynamicInfo {
    BandwidthTelemetry tx_bandwidth;
    BandwidthTelemetry rx_bandwidth;
    // max 2 ERISCs per router (BH has 2, WH has 1)
    EriscDynamicEntry erisc[2];
};

struct StaticInfo {
    uint32_t version;
    uint16_t mesh_id;
    uint16_t neighbor_mesh_id;
    uint8_t device_id;
    uint8_t neighbor_device_id;
    uint8_t direction;
    DynamicStatistics supported_stats;
    uint16_t fabric_config;
    // 1 when fabric routes over this channel, 0 on an active ethernet channel fabric does not use.
    uint8_t channel_in_use;
    uint8_t reserved;
};

struct FabricTelemetryStaticOnly {
    StaticInfo static_info;
};

struct FabricTelemetry {
    StaticInfo static_info;
    DynamicInfo dynamic_info;
    uint32_t postcode;
    uint32_t scratch[7];
};

// An inter-domain router's control block (INTER_DOMAIN_CTRL_ADDR on its active ethernet core): the host commands the
// router and reads its state here.

enum class InterDomainCommand : uint32_t {
    NONE = 0,
    CONNECT = 1,
    DISCONNECT = 2,
    FORCE_DISCONNECT = 3,
    ABORT = 4,
};

enum class InterDomainState : uint32_t {
    RESET = 0,
    LOCAL_HANDSHAKE = 1,
    DRAIN = 2,
    CONNECT = 3,
    HANDLE_CONNECT_FAIL = 4,
    SERVICE_TRAFFIC = 5,
    DISCONNECT = 6,
    WAIT_PEER_MARKER = 7,
    // the link is down: the router relays all it sends through a same-side router on another plane, for its lifetime
    RELAY = 8,
};

struct InterDomainRouterControl {
    InterDomainCommand command;
    InterDomainState state;
    uint32_t local_domain_id;
    uint32_t peer_domain_id;
    uint32_t peer_vc2_receiver_addr;
    uint32_t peer_vc2_receiver_slots;
    uint32_t peer_max_packet_size_bytes;  // a peer slot: header and payload (may differ from this router's)
    uint32_t connect_failures;
    uint32_t drained_packets;
    uint32_t connects;
    // a router owning a plane with a same-side aux router (scenario 3): nonzero while it splits onto the aux router,
    // which the host sets when the aux router connects and clears before it disconnects
    uint32_t split_enabled;
    // packets too large for the peer's slots that the router can't split (not a unicast write, fused or not): dropped
    uint32_t oversized_drops;
    uint32_t peer_marker;
    uint32_t padding1[3];
    uint32_t marker[4];
};

#if !defined(HAL_CODEGEN_SKIPS_THIS)
static_assert(sizeof(InterDomainRouterControl) == 80);
static_assert(offsetof(InterDomainRouterControl, peer_marker) % 16 == 0);
static_assert(offsetof(InterDomainRouterControl, marker) % 16 == 0);
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Router state and command (the head of every fabric router's routing table)
// ---------------------------------------------------------------------------------------------------------------------

enum class RouterCommand : uint32_t {
    // The main state where messages and credits are forwarded
    RUN = 0,
    // The router enters the pause state, which is the "hub" transitionary state to other states.
    // When paused, no messages/credits are processed by the router
    PAUSE = 1,
    // The router accepts messages but drops them instead of forwarding them.
    // The pipe to /dev/null of TT-Fabric
    DRAIN = 3,
    // Commands the router to make one link retrain attempt
    RETRAIN = 4
};

struct RouterStateManager {
    RouterState state;      // 4B, written by device, read by host
    uint8_t padding0[12];   //
    RouterCommand command;  // 4B, written by host, read by device
    uint8_t padding1[12];   //
};

// ---------------------------------------------------------------------------------------------------------------------
// Routing tables (MEM_*_ROUTING_TABLE_BASE on every fabric client core: routing_l1_info_t)
// ---------------------------------------------------------------------------------------------------------------------

// First-hop directions, packed at three bits per destination (a compressed_routing_values code each): one table per
// destination chip of this mesh (MAX_MESH_SIZE = 256: 96 bytes) and one per destination mesh (MAX_NUM_MESHES = 1024:
// 384 bytes). hostdev/fabric_common.h reads and writes entries.
struct intra_mesh_direction_table_t {
    uint8_t packed_directions[96];
} __attribute__((packed));

struct inter_mesh_direction_table_t {
    uint8_t packed_directions[384];
} __attribute__((packed));

// 1D routing-path table: MAX_CHIPS_LOWLAT_1D (64) routes of SINGLE_ROUTE_SIZE_1D (16) bytes, one per destination chip.
struct routing_path_table_1d_t {
    uint8_t paths[1024];
} __attribute__((packed));

// Destination-major 2D routing state. Shares its L1 offset with the 1D routing-path table because a fabric build uses
// exactly one routing mode. Regions are fixed-size (Routing2DCodec::ACTION_VECTOR_CAPACITY_BYTES and
// MCAST_TREE_CAPACITY_BYTES); rows within action_vectors use the live mesh shape [Y,X]:
//   y_vectors: row dst_y at byte offset dst_y * ceil(Y/4), region [0, Y*ceil(Y/4))
//   x_vectors: row dst_x at byte offset dst_x * ceil(X/4), region [Y*ceil(Y/4), Y*ceil(Y/4) + X*ceil(X/4))
// mcast_trees stores this chip's Y tree followed by its X tree.
struct route_table_2d_t {
    uint8_t action_vectors[1028];
    uint8_t mcast_trees[132];
} __attribute__((packed));

struct routing_l1_info_t {
    RouterStateManager state_manager;  // 32 bytes
    uint16_t my_mesh_id;               // Current mesh ID // 2 bytes
    uint16_t my_device_id;             // Current chip ID // 2 bytes
    intra_mesh_direction_table_t intra_mesh_direction_table;  // 96 bytes
    inter_mesh_direction_table_t inter_mesh_direction_table;  // 384 bytes
    // Union overlaps the 1D and 2D routing tables at one offset; a build uses exactly one member.
    union {
        routing_path_table_1d_t routing_path_table_1d;  // 1024 bytes
        route_table_2d_t route_table_2d;                // 1160 bytes
    };
    uint8_t exit_node_table[1024];  // MAX_NUM_MESHES
    // This chip's (y, x) coordinates and the global (Y, X) shape of its mesh. Device IDs are row-major:
    // y = id / mesh_x_size, x = id % mesh_x_size. Populated host-side with the rest of the table.
    uint8_t my_mesh_coord_y;
    uint8_t my_mesh_coord_x;
    uint8_t mesh_y_size;
    uint8_t mesh_x_size;
};

#if !defined(HAL_CODEGEN_SKIPS_THIS)
static_assert(sizeof(RouterStateManager) == 32);
static_assert(sizeof(intra_mesh_direction_table_t) == 96);
static_assert(sizeof(inter_mesh_direction_table_t) == 384);
static_assert(sizeof(routing_path_table_1d_t) == 1024);
static_assert(sizeof(route_table_2d_t) == 1160);
static_assert(offsetof(route_table_2d_t, mcast_trees) == 1028);
static_assert(offsetof(routing_l1_info_t, state_manager) % 16 == 0);
static_assert(offsetof(routing_l1_info_t, routing_path_table_1d) == 516);
static_assert(offsetof(routing_l1_info_t, route_table_2d) == 516);
static_assert(offsetof(routing_l1_info_t, exit_node_table) == 516 + 1160);
static_assert(offsetof(routing_l1_info_t, my_mesh_coord_y) == 516 + 1160 + 1024);
static_assert(offsetof(routing_l1_info_t, mesh_y_size) == 2702);
static_assert(offsetof(routing_l1_info_t, mesh_x_size) == 2703);
static_assert(sizeof(routing_l1_info_t) == 2704);
#endif

// Fabric-over-NoC routing table (MEM_ROUTING_TABLE_SIZE = 2704 bytes): for architectures that use the NoC for
// inter-device communication and a flat (global) AXI address scheme. flat_addr holds the 64-bit flat address of core
// (noc_x, noc_y) on device `device` of mesh `mesh` at offset 0, at index fabric_flat_addr_index(mesh, device, noc_x,
// noc_y) (hostdev/fabric_common.h): MAX_HORIZON_MESHES (1) x MAX_HORIZON_DEVS_PER_MESH (56) x MAX_HORIZON_NOC_X (2) x
// MAX_HORIZON_NOC_Y (3) = 336 entries.
struct fabric_flat_address_routing_l1_info_t {
    // ---- metadata: 16 bytes ----
    uint16_t my_mesh_id;    // 2 B
    uint16_t my_device_id;  // 2 B
    uint8_t my_noc_x;       // 1 B
    uint8_t my_noc_y;       // 1 B
    uint16_t _pad0;         // 2 B (align to 8 bytes)
    uint64_t _reserved;     // 8 B (reserved for future offset/window field)
    // ---- routing table: 2688 bytes ----
    uint64_t flat_addr[336];
};

#if !defined(HAL_CODEGEN_SKIPS_THIS)
static_assert(offsetof(fabric_flat_address_routing_l1_info_t, flat_addr) == 16);
static_assert(sizeof(fabric_flat_address_routing_l1_info_t) == 2704);
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Fabric connections (MEM_TENSIX_FABRIC_CONNECTIONS_BASE: tensix_fabric_connections_l1_info_t)
// ---------------------------------------------------------------------------------------------------------------------

// The fabric endpoints (ethernet channels) a core's connection table holds
static constexpr uint32_t MAX_FABRIC_ENDPOINTS = 16;

struct fabric_connection_info_t {
    uint32_t edm_buffer_base_addr;
    uint32_t edm_connection_handshake_addr;
    uint32_t edm_worker_location_info_addr;
    uint32_t buffer_index_semaphore_id;
    uint16_t buffer_size_bytes;
    uint8_t edm_direction;
    uint8_t edm_noc_x;
    uint8_t edm_noc_y;
    uint8_t num_buffers_per_channel;
    uint16_t worker_free_slots_stream_id;
} __attribute__((packed));

struct fabric_aligned_connection_info_t {
    // 16-byte aligned semaphore address for flow control
    uint32_t worker_flow_control_semaphore;
    uint32_t padding_0[3];
};

struct tensix_fabric_connections_l1_info_t {
    // Each index corresponds to ethernet channel index
    fabric_connection_info_t read_only[MAX_FABRIC_ENDPOINTS];
    uint32_t valid_connections_mask;  // bit mask indicating which connections are valid
    uint32_t padding_0[3];            // pad to 16-byte alignment
    fabric_aligned_connection_info_t read_write[MAX_FABRIC_ENDPOINTS];
};

#if !defined(HAL_CODEGEN_SKIPS_THIS)
static_assert(sizeof(fabric_connection_info_t) == 24);
static_assert(sizeof(fabric_aligned_connection_info_t) == 16);
static_assert(offsetof(tensix_fabric_connections_l1_info_t, read_write) == 400);
static_assert(sizeof(tensix_fabric_connections_l1_info_t) == 656);
#endif

// Fabric connection synchronization region in L1, for multi-RISC synchronization when opening fabric connections:
// [lock(4) | initialized(4) | connection_object(128) | padding(8)] = 144 bytes. The connection object storage follows
// at FABRIC_CONNECTION_OBJECT_OFFSET (accessed via address calculation).
struct fabric_connection_sync_t {
    uint32_t lock;         // Spinlock for mutual exclusion (0 = unlocked, 1 = locked)
    uint32_t initialized;  // 1 once the fabric connection is initialized
};

#if !defined(HAL_CODEGEN_SKIPS_THIS)
static_assert(sizeof(fabric_connection_sync_t) == 8);
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Fabric mux v2's shared blocks (in the mux's L1 map; the entries of the shared transaction-ID ring follow its header)
// ---------------------------------------------------------------------------------------------------------------------

struct FabricMuxV2SharedTridRingHeader {
    uint32_t write_count;
    uint32_t read_count;
};

struct FabricMuxV2SharedControlBlock {
    uint32_t drain_initiated;
    uint32_t forwarder_stop_tracking;
    uint32_t forwarder_done;
};

#if !defined(HAL_CODEGEN_SKIPS_THIS)
static_assert(sizeof(FabricMuxV2SharedTridRingHeader) == 8);
static_assert(sizeof(FabricMuxV2SharedControlBlock) == 12);
#endif
