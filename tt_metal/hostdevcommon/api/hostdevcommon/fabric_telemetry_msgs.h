// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// NOTE:
// This header is consumed by tt_metal/llrt/hal/codegen/codegen.sh to generate
// HAL struct accessors.  Keep all definitions to the limited subset of C++ that
// the generator supports (structs, enums, constants, and 1-D arrays).

#pragma once

#include <cstdint>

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
// router and reads its state here. The device names these tt::tt_fabric::InterDomain* (fabric_common.h); the host
// reads the block as this struct and takes its size and field offsets from the HAL's fabric_telemetry factory.
// The domain's other routers have the block too, for its source_drop words and refused_packets.

enum class InterDomainCommand : uint32_t {
    NONE = 0,
    CONNECT = 1,
    DISCONNECT = 2,
    FORCE_DISCONNECT = 3,
    ABORT = 4,
    // in source_drop_request only: drop VC2 packets from source_drop_domain. NONE there ends it
    DROP_SOURCE = 5,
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
    // the peer's disconnect marker did not come within disconnect_timeout_ms: until FORCE_DISCONNECT, the router
    // finishes every other request without acting, and a late marker does not move it
    NOTIFY_HOST = 9,
};

struct InterDomainRouterControl {
    uint32_t command;  // Host-owned request word.
    InterDomainState state;
    uint32_t local_domain_id;
    uint32_t peer_domain_id;
    uint32_t peer_vc2_receiver_addr;
    uint32_t peer_vc2_receiver_slots;
    uint32_t peer_max_packet_size_bytes;  // a peer slot: header and payload (may differ from this router's)
    uint32_t connect_failures;
    uint32_t drained_packets;
    uint32_t connects;
    uint32_t sender_drained_packets;  // Forwarding- and worker-channel drops in DRAIN.
    uint32_t command_ack;             // The teardown master owns acknowledgments.
    // The sender queue delivers a full marker line. A disconnect also sets the first word to the connection ID.
    uint32_t peer_marker;
    uint32_t peer_connection_id;
    uint32_t peer_mesh_id;
    uint32_t peer_device_id;
    uint32_t marker[4];
    // The host and marker producers share this line. Keep router stores on separate lines because marker
    // increments have independent writers. A zero target denotes no active wave.
    uint32_t marker_count;
    uint32_t marker_target;
    uint32_t confirmed_sender_drained_packets;
    uint32_t confirmed_drained_packets;
    uint32_t marker_payload[4];  // Reserved for a 16-byte marker payload.
    // The credit queue delivers a separate copy of the marker line.
    uint32_t peer_flag_reserved;  // Reserved for the peer's marker[0].
    // Received connection ID. Zero means no flag.
    uint32_t peer_flag;
    uint32_t padding2[2];  // Keep host writes off the peer's flag line.
    // a router owning a plane with a same-side aux router (scenario 3): nonzero while it splits onto the aux router,
    // which the host sets when the aux router connects and clears before it disconnects
    uint32_t split_enabled;
    // The limit, in ms, of a DISCONNECT's wait for the peer's marker, read with the request. Zero sets no limit.
    uint32_t disconnect_timeout_ms;
    // Host-only, no firmware access: 1 once the host has recorded the current wave's drop counters in the
    // confirmed words, else 0.
    uint32_t wave_drops_recorded;
    // Host-only. Monotonic for this router's lifetime, including across successful connects.
    uint32_t wave_generation;
    // VC2 slots rejected by this receiver since router initialization, those from source_drop_domain included.
    uint32_t refused_packets;
    // packets too large for the peer's slots that the router can't split (not a unicast write, fused or not): dropped
    uint32_t oversized_drops;
    uint32_t invalid_source_fault;  // Receiver-owned. Zero or the first invalid source channel from the peer.
    uint32_t connection_id;         // Host-owned. Nonzero ID of the current CONNECT attempt.
    // On every router of the domain, with or without an inter-domain link. Host-owned: a numbered DROP_SOURCE or NONE.
    uint32_t source_drop_request;
    uint32_t source_drop_domain;  // Host-owned. Changes only while a finished NONE is the latest request.
    // Receiver-owned: the last request finished. NONE finishes once nothing is dropped. DROP_SOURCE finishes once the
    // router drops and every slot it filled downstream before that has been credited back.
    uint32_t source_drop_ack;
    uint32_t padding3;  // Fills the line.
};
