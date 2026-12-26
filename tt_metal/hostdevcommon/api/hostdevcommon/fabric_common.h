// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstddef>
#include <array>  // Routing2DCodec::fwd_dirs
#include <type_traits>

#include "hostdevcommon/fabric_telemetry_msgs.h"

namespace tt::tt_fabric {

// Forward declarations to avoid including heavy host-only headers here
class FabricNodeId;
class ControlPlane;

using chan_id_t = std::uint8_t;
using routing_plane_id_t = std::uint8_t;

static constexpr std::uint32_t CLIENT_INTERFACE_SIZE = 3280;
static constexpr std::uint32_t PACKET_WORD_SIZE_BYTES = 16;

// Every FABRIC_KERNEL_HEARTBEAT_PERIOD_ITERS main-loop iterations, the fabric router writes
// FABRIC_KERNEL_HEARTBEAT_MAGIC | (16-bit iteration count) to a word owned by the base ethernet firmware.
static constexpr std::uint32_t FABRIC_KERNEL_HEARTBEAT_ADDR_WORMHOLE = 0x1F80;
static constexpr std::uint32_t FABRIC_KERNEL_HEARTBEAT_ADDR_BLACKHOLE = 0x7CC70;
static constexpr std::uint32_t FABRIC_KERNEL_HEARTBEAT_MAGIC = 0xDCBA0000;
static constexpr std::uint32_t FABRIC_KERNEL_HEARTBEAT_MAGIC_MASK = 0xFFFF0000;
static constexpr std::uint32_t FABRIC_KERNEL_HEARTBEAT_PERIOD_ITERS = 64;

// Whether an ERISC writes `statistic` in its router's FabricTelemetry: its telemetry is on, and the statistic's bit is
// in its stats mask.
constexpr bool is_telemetry_statistic_written(
    bool telemetry_enabled, std::uint8_t stats_mask, DynamicStatistics statistic) {
    return telemetry_enabled && (stats_mask & static_cast<std::uint8_t>(statistic)) != 0;
}

// Constants for fabric mesh configuration
static constexpr std::uint32_t MAX_MESH_SIZE = 256;
static constexpr std::uint32_t MAX_NUM_MESHES = 1024;
static constexpr uint32_t MAX_HORIZON_MESHES = 1;
static constexpr uint32_t MAX_HORIZON_DEVS_PER_MESH = 56;  // (2704-16)/(2*3*8) = 56 devices
static constexpr uint32_t MAX_HORIZON_NOC_X = 2;           // from horizon_2x3_att_config.h
static constexpr uint32_t MAX_HORIZON_NOC_Y = 3;           // from horizon_2x3_att_config.h
// ATT window constants — from horizon_2x3_att_config.h; update if the ATT config changes.
static constexpr uint64_t HORIZON_LOCAL_WINDOW_COMPARE = 0x1800000000ULL;   // LOCAL_WINDOW.compare
static constexpr uint32_t HORIZON_LOCAL_WINDOW_MASK_BITS = 33;              // LOCAL_WINDOW.mask_bits
static constexpr uint64_t HORIZON_REMOTE_WINDOW_COMPARE = 0x1000000000ULL;  // REMOTE_WINDOW.compare
static constexpr uint32_t HORIZON_REMOTE_WINDOW_MASK_BITS = 32;             // REMOTE_WINDOW.mask_bits
static constexpr uint32_t HORIZON_REMOTE_ENDPOINT_SHIFT = 26;               // REMOTE_WINDOW.endpoint_shift
static constexpr uint32_t HORIZON_ATT_WORKER_GRID_X = 2;                    // ATT_WORKER_GRID_X

constexpr std::uint8_t USE_DYNAMIC_CREDIT_ADDR = 255;

static constexpr std::size_t MAX_CHANNEL_BUFFER_SLOTS = UINT8_MAX / 2;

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

// ============================================================================
// Fabric Router Stream Registers
// ============================================================================
// The router's stream-register tables and the packed words that go with them. The builder emits a table's named args
// for every index below its size, and the kernel reads them by the same size.

// An Ethernet core's NoC overlay stream registers (ETH_NOC_NUM_STREAMS in noc_overlay_parameters.h, which is
// architecture-private): 32 on Wormhole, Blackhole and Quasar. Tensix cores have 64.
constexpr uint32_t num_eth_stream_registers = 32;

// Marks a consumer absent from the current configuration: the host writes it into the named CT args,
// and the kernel skips initialising any entry reading it. Out of the 0..31 register range, so it can
// never collide with a real register.
static constexpr uint32_t k_unused_stream_id = 32;
static_assert(k_unused_stream_id >= num_eth_stream_registers, "k_unused_stream_id must be outside the register range");

// # of unique TO_RECEIVER_<c>_PKTS_SENT_ID names: one per receiver channel position.
constexpr uint32_t num_receiver_pkts_sent_names = 3;
// # of unique TO_SENDER_<p>_PKTS_ACKED_ID names, by the link peer's sender position: VC0's senders (including an
// inter-domain fabric's sixth VC0 relay sender; VC1 and VC2 never have first-level acks).
constexpr uint32_t num_pkts_acked_names = 6;
// # of unique TO_SENDER_<p>_PKTS_COMPLETED_ID names, by the link peer's sender position: positions 0..8. Position 9 is
// VC2's worker-type sender, with no router completion; positions 10..13 are a forwarding VC2's senders, which use
// counters.
constexpr uint32_t num_pkts_completed_names = 9;
// # of unique VC<v>_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_<e>_STREAM_ID names: one per direction a downstream router can be
// in, named from 1.
constexpr uint32_t num_downstream_free_slots_names_per_vc = 4;

// DOWNSTREAM_VC<v>_SENDER_POSITIONS: for each downstream entry, the fabric position of the sender channel there that
// takes this router's traffic, in a field of this many bits, entry 0 lowest.
constexpr uint32_t downstream_sender_position_bits = 4;
static_assert(
    num_downstream_free_slots_names_per_vc * downstream_sender_position_bits <= 32,
    "a VC's downstream sender positions must fit in one word");

// The count in a stream credit register (packets received, free slots). A count never exceeds its channel's slot
// count, and every channel static_asserts its slot count against this mask, so the low 11 bits hold it.
inline constexpr std::uint32_t stream_count_mask = 0x7FF;

// ERISC sync. The phases a router's ERISCs pass together, in order. At each, the teardown master writes START with the
// phase into the ERISC sync stream register (MULTI_RISC_TEARDOWN_SYNC_STREAM_ID), the other ERISC answers with ANSWER
// and the phase, and the master clears the register to IDLE. A single-ERISC router never writes it.
enum class EriscSyncPhase : std::uint32_t {
    STREAMS_SET = 1,       // stream registers initialized
    SETUP_DONE = 2,        // channels and connections set up locally
    HANDSHAKE_DONE = 3,    // Ethernet and local-router handshakes done
    DOWNSTREAMS_OPEN = 4,  // downstream connections opened
    CMD_BUFS_SET = 5,      // forwarding command buffers programmed
    CONNECTED = 6,         // static upstream connections in
    TEARDOWN_START = 7,
    TRANSACTIONS_DONE = 8,
    TEARDOWN_DONE = 9,
    DRAINED = 10,
    PEER_CONNECTED = 11,
    SERVICE_DONE = 12,
    MARKERS_EXCHANGED = 13,
};

// Where the ERISCs are in a sync.
enum class EriscSyncStep : std::uint32_t {
    // Between syncs: the master cleared the register.
    IDLE = 0,
    // The teardown master started the phase, and waits for the other ERISC's answer.
    START = 0x0A00,
    // The other ERISC answered the phase; the master hasn't cleared the register yet.
    ANSWER = 0x0B00,
};

// The bits of the ERISC sync register the ERISCs compare.
inline constexpr std::uint32_t k_erisc_sync_mask = 0x1FFF;

// The value the ERISC sync register holds at `step` of `phase`. IDLE holds 0, whatever the phase.
constexpr std::uint32_t make_erisc_sync_value(EriscSyncStep step, EriscSyncPhase phase) {
    if (step == EriscSyncStep::IDLE) {
        return 0;
    }
    return static_cast<std::uint32_t>(step) | static_cast<std::uint32_t>(phase);
}

// Context switch. The state in the retrain sync stream register (ETH_RETRAIN_LINK_SYNC_STREAM_ID), through which the
// context-switch master (the ERISC with enable_context_switch) parks the router's other ERISC while it hands the core
// to the base firmware. Read and written as a whole word.
enum class CoordinatedEriscContextSwitchState : std::uint32_t {
    // Set by the master at init; the default.
    NORMAL_EXECUTION = 0,
    // Set by the master: about to switch. The other ERISC checks for it each round.
    RETRAIN_INTENT = 1,
    // Set by the other ERISC: parked. The master waits for it before switching.
    INTENT_ACK = 2,
    // Set by the master: switch done. The other ERISC waits for it.
    RETRAIN_COMPLETE = 3,
    // Set by the other ERISC: resuming. The master waits for it, then sets NORMAL_EXECUTION.
    COMPLETE_ACK = 4,
};

// Three-bit encodings for the packed first-hop direction tables. These are independent of the
// destination-major 2D action maps below.
enum class compressed_routing_values : std::uint8_t {
    COMPRESSED_EAST = 0,
    COMPRESSED_WEST = 1,
    COMPRESSED_NORTH = 2,
    COMPRESSED_SOUTH = 3,
    COMPRESSED_Z = 4,
    COMPRESSED_INVALID_DIRECTION = 5,            // Maps to INVALID_DIRECTION (0xDD)
    COMPRESSED_INVALID_ROUTING_TABLE_ENTRY = 6,  // Maps to INVALID_ROUTING_TABLE_ENTRY (0xFF)
};

// First-hop direction table packed at three bits per destination.
template <std::uint32_t ArraySize>
struct __attribute__((packed)) direction_table_t {
    static constexpr std::uint32_t BITS_PER_COMPRESSED_ENTRY = 3;
    static constexpr std::uint8_t COMPRESSED_ENTRY_MASK = 0x7;                // 3-bit mask (2^3 - 1)
    static constexpr std::uint32_t BITS_PER_BYTE = sizeof(std::uint8_t) * 8;  // 8 bits in a byte
    static_assert(
        (ArraySize * BITS_PER_COMPRESSED_ENTRY) % BITS_PER_BYTE == 0,
        "ArraySize * BITS_PER_COMPRESSED_ENTRY must be divisible by BITS_PER_BYTE for optimal packing");

    // 3 bits per entry, so 8 entries per 3 bytes (24 bits)
    // For 1024 entries: 1024 * 3 / 8 = 384 bytes
    std::uint8_t packed_directions[ArraySize * BITS_PER_COMPRESSED_ENTRY / BITS_PER_BYTE];

    // Readers, usable on host and device (defined below the struct).
    inline std::uint8_t get_direction(std::uint16_t index) const;
    inline std::uint8_t decompress_value(std::uint8_t compressed_value) const;
    inline std::uint8_t get_original_direction(std::uint16_t index) const;

#if !defined(KERNEL_BUILD) && !defined(FW_BUILD)
    // Host-side methods (declared here, implemented in compressed_direction_table.cpp):
    void set_direction(std::uint16_t index, std::uint8_t direction);
    std::uint8_t compress_value(std::uint8_t original_value) const;
    void set_original_direction(std::uint16_t index, std::uint8_t original_direction);
#endif
};

template <std::uint32_t ArraySize>
inline std::uint8_t direction_table_t<ArraySize>::get_direction(std::uint16_t index) const {
    std::uint32_t bit_index = index * BITS_PER_COMPRESSED_ENTRY;
    std::uint32_t byte_index = bit_index / BITS_PER_BYTE;
    std::uint32_t bit_offset = bit_index % BITS_PER_BYTE;

    if (bit_offset <= BITS_PER_BYTE - BITS_PER_COMPRESSED_ENTRY) {
        // All 3 bits are in the same byte
        return (packed_directions[byte_index] >> bit_offset) & COMPRESSED_ENTRY_MASK;
    } else {
        // Bits span across two bytes
        std::uint8_t low_bits =
            (packed_directions[byte_index] >> bit_offset) & ((1 << (BITS_PER_BYTE - bit_offset)) - 1);
        std::uint8_t high_bits = (packed_directions[byte_index + 1] &
                                  ((1 << (BITS_PER_COMPRESSED_ENTRY - (BITS_PER_BYTE - bit_offset))) - 1))
                                 << (BITS_PER_BYTE - bit_offset);
        return low_bits | high_bits;
    }
}

template <std::uint32_t ArraySize>
inline std::uint8_t direction_table_t<ArraySize>::decompress_value(std::uint8_t compressed_value) const {
    switch (static_cast<compressed_routing_values>(compressed_value)) {
        case compressed_routing_values::COMPRESSED_EAST: return eth_chan_directions::EAST;
        case compressed_routing_values::COMPRESSED_WEST: return eth_chan_directions::WEST;
        case compressed_routing_values::COMPRESSED_NORTH: return eth_chan_directions::NORTH;
        case compressed_routing_values::COMPRESSED_SOUTH: return eth_chan_directions::SOUTH;
        case compressed_routing_values::COMPRESSED_Z: return eth_chan_directions::Z;
        case compressed_routing_values::COMPRESSED_INVALID_DIRECTION: return eth_chan_magic_values::INVALID_DIRECTION;
        case compressed_routing_values::COMPRESSED_INVALID_ROUTING_TABLE_ENTRY:
        default: return eth_chan_magic_values::INVALID_ROUTING_TABLE_ENTRY;
    }
}

template <std::uint32_t ArraySize>
inline std::uint8_t direction_table_t<ArraySize>::get_original_direction(std::uint16_t index) const {
    return decompress_value(get_direction(index));
}

// ============================================================================
// Dynamic Packet Header Configuration
// ============================================================================

// Compile-time packet-header configuration. FabricContext selects and injects these values for
// device builds; defaults support host compilation and translation units without fabric defines.
struct FabricHeaderConfig {
    // 1D Routing Configuration
#ifdef FABRIC_1D_PKT_HDR_EXTENSION_WORDS
    static constexpr uint32_t LOW_LATENCY_EXTENSION_WORDS = FABRIC_1D_PKT_HDR_EXTENSION_WORDS;
#else
    // Default for host compilation or if not specified (Backward Compatibility)
    static constexpr uint32_t LOW_LATENCY_EXTENSION_WORDS = 1;
#endif

    // Derived Constants (Centralized Logic)
    static constexpr uint32_t LOW_LATENCY_NUM_WORDS = 1 + LOW_LATENCY_EXTENSION_WORDS;

#ifdef FABRIC_2D_PKT_HDR_ROUTE_BUFFER_SIZE
    static constexpr uint32_t MESH_ROUTE_BUFFER_SIZE = FABRIC_2D_PKT_HDR_ROUTE_BUFFER_SIZE;
#else
    static constexpr uint32_t MESH_ROUTE_BUFFER_SIZE = 36;  // 96 B header with the 60 B fixed fields
#endif

    // Validation (Fail fast)
    static_assert(LOW_LATENCY_EXTENSION_WORDS <= 3, "Only supports up to 3 extension words (64 hops)");
};

// Centralized 1D low-latency routing field constants.
struct RoutingFieldsConstants {
    struct LowLatency {
        // What the router does at a hop (the value of the hop's FIELD_WIDTH-bit field).
        enum HopAction : uint32_t {
            NOOP = 0b00,
            WRITE_ONLY = 0b01,
            FORWARD_ONLY = 0b10,
            WRITE_AND_FORWARD = 0b11,
        };
        static constexpr uint32_t FIELD_WIDTH = 2;
        static constexpr uint32_t FIELD_MASK = 0b11;
        static constexpr uint32_t BASE_HOPS = 16;               // Hops per 32-bit word
        static constexpr uint32_t FWD_ONLY_FIELD = 0xAAAAAAAA;  // 32-bit pattern (all FORWARD_ONLY)
        static constexpr uint32_t WR_ONLY_FIELD = 0x55555555;   // 32-bit pattern (all WRITE_ONLY)
    };
};

// ============================================================================
// 2D action-map codec (destination-major ABI)
// ============================================================================
// L1 holds destination-major, per-axis 2-bit action vectors (y_vectors[dst_y][cur_y],
// x_vectors[dst_x][cur_x]); packets carry the widened form, one action byte per logical coordinate,
// with route_buffer_y[Y] immediately followed by route_buffer_x[X]. The control plane generates the
// 2-bit tables, workers widen them into packets at setup, and the router decodes an action byte using
// its own coordinate.
namespace routing_2d_detail {

struct Routing2DRouteTableCapacity {
    uint32_t action_vectors;
    uint32_t mcast_trees;
    uint32_t total;
};

// The packed-row footprint is largest at the longest representable axis. The orthogonal extent is
// bounded by the total device count; both orientations have the same footprint.
constexpr Routing2DRouteTableCapacity derive_2d_route_table_capacity(
    uint32_t max_axis_size, uint32_t max_mesh_size, uint32_t actions_per_byte, uint32_t tree_edge_bytes) {
    const uint32_t orthogonal_axis_size = max_mesh_size / max_axis_size;
    const uint32_t vector_bytes =
        max_axis_size * ((max_axis_size + actions_per_byte - 1) / actions_per_byte) +
        orthogonal_axis_size * ((orthogonal_axis_size + actions_per_byte - 1) / actions_per_byte);
    const uint32_t tree_bytes = tree_edge_bytes * ((max_axis_size - 1) + (orthogonal_axis_size - 1));
    return {vector_bytes, tree_bytes, vector_bytes + tree_bytes};
}

}  // namespace routing_2d_detail

// The two mesh axes. Values match the control plane's axis_dim and the FABRIC_EXPRESS_AXIS define:
// 0 is the Y axis (N/S travel), 1 is the X axis (E/W travel).
enum class Fabric2DAxis : std::uint8_t { Y = 0, X = 1 };

struct Routing2DCodec {
    // ---- Packet action byte -------------------------------------------------
    // One-hot per output port; bits 0..4 intentionally match eth_chan_directions so the action bit
    // for a direction is (1 << direction). Bit 5 requests local delivery at the current chip.
    // Bits 6..7 are reserved and remain zero in codec-generated maps.
    enum ActionBit : uint8_t {
        ACTION_EAST = 0b00000001,
        ACTION_WEST = 0b00000010,
        ACTION_NORTH = 0b00000100,
        ACTION_SOUTH = 0b00001000,
        ACTION_Z = 0b00010000,
        ACTION_LOCAL_DELIVER = 0b00100000,
    };
    static constexpr uint8_t ACTION_ETH_MASK = ACTION_EAST | ACTION_WEST | ACTION_NORTH | ACTION_SOUTH | ACTION_Z;

    static constexpr uint8_t action_bit(eth_chan_directions dir) { return static_cast<uint8_t>(1u << dir); }

    // ---- 2-bit L1 vector encodings ------------------------------------------
    // One code set serves both axes; the axis a row belongs to gives each code its direction.
    // STOP means the destination coordinate on this axis is reached (or the row is not traversed).
    // DECREASING is north on Y and west on X; INCREASING is south on Y and east on X. Z is the
    // intra-mesh express (skip) link. A mesh carries chords on one axis only, so only that axis's
    // rows ever hold CODE_Z.
    static constexpr uint8_t CODE_STOP = 0;
    static constexpr uint8_t CODE_DECREASING = 1;
    static constexpr uint8_t CODE_INCREASING = 2;
    static constexpr uint8_t CODE_Z = 3;

    // The cardinal pair that travels along an axis.
    static constexpr eth_chan_directions decreasing_direction(Fabric2DAxis axis) {
        return axis == Fabric2DAxis::Y ? eth_chan_directions::NORTH : eth_chan_directions::WEST;
    }
    static constexpr eth_chan_directions increasing_direction(Fabric2DAxis axis) {
        return axis == Fabric2DAxis::Y ? eth_chan_directions::SOUTH : eth_chan_directions::EAST;
    }
    static constexpr uint8_t cardinal_actions(Fabric2DAxis axis) {
        return action_bit(decreasing_direction(axis)) | action_bit(increasing_direction(axis));
    }

    // ---- Packed-row helpers ---------------------------------------------------
    // Rows hold ceil(axis/4) bytes, 4 entries per byte, entry 0 at the LSBs of byte 0.
    static constexpr uint32_t BITS_PER_ACTION = 2;
    static constexpr uint32_t ACTIONS_PER_BYTE = 4;

    static constexpr uint32_t row_bytes(uint32_t axis_size) {
        return (axis_size + ACTIONS_PER_BYTE - 1) / ACTIONS_PER_BYTE;
    }
    // Destination-major table footprint: one packed row per destination coordinate.
    static constexpr uint32_t table_bytes(uint32_t axis_size) { return axis_size * row_bytes(axis_size); }

    static uint8_t get_action_2bit(const std::uint8_t* packed_row, uint32_t index) {
        const uint32_t byte_index = index / ACTIONS_PER_BYTE;
        const uint32_t shift = (index % ACTIONS_PER_BYTE) * BITS_PER_ACTION;
        return static_cast<uint8_t>((packed_row[byte_index] >> shift) & 0b11);
    }

    // ---- Widen (2-bit -> one-hot action byte) -----------------------------------
    //   code            Y action    X action
    //   00 STOP         0           0
    //   01 DECREASING   NORTH 0x04  WEST 0x02
    //   10 INCREASING   SOUTH 0x08  EAST 0x01
    //   11 Z            Z 0x10      Z 0x10
    // STOP widens to 0; the caller pokes ACTION_LOCAL_DELIVER at its own coordinate afterwards.
    // Format-level: Z widens on either axis. Fabric2DRoutingConfig::widen masks it off the axis that
    // carries no chords in a build; widen_packed_byte below widens a whole packed row byte the same way.
    static constexpr uint8_t widen(Fabric2DAxis axis, uint8_t code) {
        switch (code) {
            case CODE_DECREASING: return action_bit(decreasing_direction(axis));
            case CODE_INCREASING: return action_bit(increasing_direction(axis));
            case CODE_Z: return ACTION_Z;
            default: return 0;
        }
    }

private:
    static constexpr uint32_t LOW_BIT_OF_EACH_BYTE = 0x01010101u;
    static constexpr uint32_t LOW_2_BITS_OF_EACH_BYTE = 0x03030303u;

    // Given one cardinal code per byte, shift the bits to NORTH/SOUTH on Y or swap them to WEST/EAST on X.
    __attribute__((always_inline)) static constexpr uint32_t widen_directions(Fabric2DAxis axis, uint32_t codes) {
        return axis == Fabric2DAxis::Y ? codes << 2 : ((codes << 1) | (codes >> 1)) & LOW_2_BITS_OF_EACH_BYTE;
    }

    // Move code i (bits 2i..2i+1) into the low two bits of byte i.
    //   row byte  dd cc bb aa  ->  word  000000dd 000000cc 000000bb 000000aa   (aa is code 0)
    __attribute__((always_inline)) static constexpr uint32_t one_code_per_byte(uint32_t row_byte) {
        return (row_byte | row_byte << 6 | row_byte << 12 | row_byte << 18) & LOW_2_BITS_OF_EACH_BYTE;
    }

public:
    // Code i of a packed row byte (bits 2i..2i+1) becomes action byte i of the result, as widen gives it. Z codes (11)
    // are cleared before the cardinal codes widen, then become ACTION_Z when z_widens (the axis has express links).
    __attribute__((always_inline)) static constexpr uint32_t widen_packed_byte(
        Fabric2DAxis axis, uint8_t packed, bool z_widens) {
        const uint32_t codes = one_code_per_byte(packed);
        const uint32_t is_z = codes & (codes >> 1) & LOW_BIT_OF_EACH_BYTE;
        const uint32_t cardinal_codes = codes ^ (is_z | (is_z << 1));
        const uint32_t actions = widen_directions(axis, cardinal_codes);
        return z_widens ? actions | is_z * ACTION_Z : actions;
    }

    // Reverse-tree edges contain a single two-bit code. Z is valid on either axis.
    static constexpr uint8_t mcast_edge_action(Fabric2DAxis axis, uint8_t code) {
        return code == CODE_Z ? static_cast<uint8_t>(ACTION_Z) : static_cast<uint8_t>(widen_directions(axis, code));
    }

    // Inverse of widen for the directions an axis can encode; INVALID_CODE for any other direction.
    static constexpr uint8_t INVALID_CODE = 0xFF;
    static constexpr uint8_t encode(Fabric2DAxis axis, eth_chan_directions dir) {
        if (dir == eth_chan_directions::Z) {
            return CODE_Z;
        }
        if (dir == decreasing_direction(axis)) {
            return CODE_DECREASING;
        }
        if (dir == increasing_direction(axis)) {
            return CODE_INCREASING;
        }
        return INVALID_CODE;
    }

    // ---- L1 region sizing -------------------------------------------------------
    // Packed reverse-tree descriptors use 6-bit row indices. Fixed regions prevent one representation
    // from consuming another's capacity; both maxima are reached by 64x4 and 4x64 meshes.
    static constexpr uint32_t MAX_AXIS_SIZE = 64;
    static constexpr uint32_t MCAST_TREE_EDGE_BYTES = 2;
    static_assert(MAX_MESH_SIZE % MAX_AXIS_SIZE == 0);
    static constexpr uint32_t MAX_ORTHOGONAL_AXIS_SIZE = MAX_MESH_SIZE / MAX_AXIS_SIZE;
    static constexpr auto ROUTE_TABLE_CAPACITY = routing_2d_detail::derive_2d_route_table_capacity(
        MAX_AXIS_SIZE, MAX_MESH_SIZE, ACTIONS_PER_BYTE, MCAST_TREE_EDGE_BYTES);
    static constexpr uint32_t ACTION_VECTOR_CAPACITY_BYTES = ROUTE_TABLE_CAPACITY.action_vectors;
    static constexpr uint32_t MCAST_TREE_CAPACITY_BYTES = ROUTE_TABLE_CAPACITY.mcast_trees;
    static constexpr uint32_t ROUTE_TABLE_CAPACITY_BYTES = ROUTE_TABLE_CAPACITY.total;

    // ---- Multicast reverse-tree region -------------------------------------------
    // The fixed tree region follows the fixed vector region. Within it, Y precedes X and the X offset
    // depends only on the live Y tree's edge count.
    // A rooted tree with one parent per non-root row has n-1 edges; a single-row axis has none.
    static constexpr uint32_t mcast_tree_edge_count(uint32_t axis_size) { return axis_size > 1 ? axis_size - 1 : 0; }

    static constexpr uint32_t mcast_tree_x_offset(uint32_t y_size) {
        return MCAST_TREE_EDGE_BYTES * mcast_tree_edge_count(y_size);
    }

    // Packed edge fields: two 6-bit row indices, fixed by the Y <= 64 bound, plus a parent_output
    // holding this axis's 2-bit vector code, so it widens through widen(axis, code).
    // Packed edge layout (16 bits):
    //
    //    15  14 | 13  12 | 11  10   9   8   7   6 |  5   4   3   2   1   0
    //   --------+--------+-------------------------+------------------------
    //    unused | output |       parent row        |       child row
    //    (zero) | 2 bits |         6 bits          |         6 bits
    //
    // Example, Y axis: "to reach row 3, row 2 sends S" (child 3, parent 2, output Y2_SOUTH = 2):
    //
    //      00   |   10   |         000010          |         000011         = 0x2083
    //
    // mcast_edge_child(0x2083) == 3, mcast_edge_parent(0x2083) == 2, mcast_edge_output(0x2083) == Y2_SOUTH.
    static constexpr uint32_t MCAST_EDGE_COORD_BITS = 6;
    static constexpr uint32_t MCAST_EDGE_COORD_MASK = (1u << MCAST_EDGE_COORD_BITS) - 1;
    static constexpr uint32_t MCAST_EDGE_PARENT_SHIFT = MCAST_EDGE_COORD_BITS;
    static constexpr uint32_t MCAST_EDGE_OUTPUT_SHIFT = 2 * MCAST_EDGE_COORD_BITS;
    static constexpr uint32_t MCAST_EDGE_OUTPUT_MASK = (1u << BITS_PER_ACTION) - 1;
    static_assert((1u << MCAST_EDGE_COORD_BITS) >= MAX_AXIS_SIZE, "a row field must address every row of an axis");
    static_assert(
        MCAST_EDGE_OUTPUT_SHIFT + BITS_PER_ACTION <= 8 * MCAST_TREE_EDGE_BYTES,
        "the three edge fields must fit in MCAST_TREE_EDGE_BYTES");

    static constexpr std::uint16_t mcast_edge_pack(uint32_t child, uint32_t parent, uint8_t output) {
        return static_cast<std::uint16_t>(
            (child & MCAST_EDGE_COORD_MASK) | ((parent & MCAST_EDGE_COORD_MASK) << MCAST_EDGE_PARENT_SHIFT) |
            ((output & MCAST_EDGE_OUTPUT_MASK) << MCAST_EDGE_OUTPUT_SHIFT));
    }
    static constexpr int mcast_edge_child(std::uint16_t packed) { return packed & MCAST_EDGE_COORD_MASK; }
    static constexpr int mcast_edge_parent(std::uint16_t packed) {
        return (packed >> MCAST_EDGE_PARENT_SHIFT) & MCAST_EDGE_COORD_MASK;
    }
    static constexpr std::uint8_t mcast_edge_output(std::uint16_t packed) {
        return static_cast<std::uint8_t>((packed >> MCAST_EDGE_OUTPUT_SHIFT) & MCAST_EDGE_OUTPUT_MASK);
    }

    // Byte-wise so neither side has to reason about halfword alignment inside a packed union.
    static std::uint16_t get_mcast_tree_edge(const std::uint8_t* region, uint32_t index) {
        const uint32_t byte_index = index * MCAST_TREE_EDGE_BYTES;
        return static_cast<std::uint16_t>(
            region[byte_index] | (static_cast<std::uint16_t>(region[byte_index + 1]) << 8));
    }

    static const std::uint8_t* y_row(const std::uint8_t* table, uint32_t y_size, uint32_t dst_y) {
        return table + dst_y * row_bytes(y_size);
    }
    static const std::uint8_t* x_row(const std::uint8_t* table, uint32_t y_size, uint32_t x_size, uint32_t dst_x) {
        return table + table_bytes(y_size) + dst_x * row_bytes(x_size);
    }

    // ---- Decode (packet-side action selection) -----------------------------------
    // Y row while it still holds an action, X row once it is spent. Independent of facing. Both bytes are read up
    // front, so the X load does not wait on the Y test.
    static std::uint8_t decode_action_y_first(
        const volatile std::uint8_t* route_buffer, std::uint32_t local_y, std::uint32_t local_x, std::uint32_t y_size) {
        const std::uint8_t action_y = route_buffer[local_y];
        const std::uint8_t action_x = route_buffer[y_size + local_x];
        return action_y != 0 ? action_y : action_x;
    }

    // The router at logical (local_y, local_x) reads its action byte from the packet's flat [Y | X]
    // route buffer. E/W-facing routers consume X only; N/S-facing routers consume Y whenever the
    // whole Y byte is nonzero, and X otherwise. A Z-facing router decodes like the cardinal routers
    // on the express axis (EXPRESS_AXIS, the axis the mesh's chords run along): X only when that
    // axis is X (chords along E/W), Y-first otherwise. Device routers do not call this directly --
    // Fabric2DRoutingConfig::decode_action supplies this build's axis.
    template <eth_chan_directions MY_DIR, Fabric2DAxis EXPRESS_AXIS>
    static std::uint8_t decode_action(
        const volatile std::uint8_t* route_buffer, std::uint32_t local_y, std::uint32_t local_x, std::uint32_t y_size) {
        if constexpr (
            MY_DIR == eth_chan_directions::EAST || MY_DIR == eth_chan_directions::WEST ||
            (MY_DIR == eth_chan_directions::Z && EXPRESS_AXIS == Fabric2DAxis::X)) {
            return route_buffer[y_size + local_x];
        } else {
            return decode_action_y_first(route_buffer, local_y, local_x, y_size);
        }
    }

    // The four eth outputs available to a router facing MY_DIR, in compact dispatch slot order:
    // base order {E, W, N, S, Z} with the self direction removed, since there is no return path.
    template <eth_chan_directions MY_DIR>
    static constexpr std::array<eth_chan_directions, 4> fwd_dirs() {
        if constexpr (MY_DIR == eth_chan_directions::EAST) {
            return {
                eth_chan_directions::WEST,
                eth_chan_directions::NORTH,
                eth_chan_directions::SOUTH,
                eth_chan_directions::Z};
        } else if constexpr (MY_DIR == eth_chan_directions::WEST) {
            return {
                eth_chan_directions::EAST,
                eth_chan_directions::NORTH,
                eth_chan_directions::SOUTH,
                eth_chan_directions::Z};
        } else if constexpr (MY_DIR == eth_chan_directions::NORTH) {
            return {
                eth_chan_directions::EAST,
                eth_chan_directions::WEST,
                eth_chan_directions::SOUTH,
                eth_chan_directions::Z};
        } else if constexpr (MY_DIR == eth_chan_directions::SOUTH) {
            return {
                eth_chan_directions::EAST,
                eth_chan_directions::WEST,
                eth_chan_directions::NORTH,
                eth_chan_directions::Z};
        } else {  // Z-facing: the express link lands into the local cardinal plane only
            return {
                eth_chan_directions::EAST,
                eth_chan_directions::WEST,
                eth_chan_directions::NORTH,
                eth_chan_directions::SOUTH};
        }
    }

    // ---- Router outputs -----------------------------------------------------------
    // The compact entry of direction `dir` (dir != facing) on a router facing `facing`: its index in fwd_dirs, which
    // lists the other directions in enum order, skipping the facing.
    static constexpr uint32_t compact_index_on(eth_chan_directions facing, eth_chan_directions dir) {
        return dir < facing ? static_cast<uint32_t>(dir) : static_cast<uint32_t>(dir) - 1;
    }

    // The live downstreams of a 2D router facing MY_DIR on one VC, as a mask with bit d set for direction d (an
    // action bit). `entry_count` is the size of its downstream array on that VC (the first entries of fwd_dirs). Every
    // entry is live except, on an E/W-facing router that does not turn packets, the N and S ones. A router turns
    // packets when it is an intermesh router (a landing decodes Y first) or an intramesh router on an exit chip (a
    // packet may leave the mesh in any direction); any other E/W router decodes Y first and never turns one onto N/S.
    template <eth_chan_directions MY_DIR>
    static constexpr std::uint32_t live_downstreams(
        std::size_t entry_count, bool is_intermesh_router, bool is_intramesh_router_on_edge) {
        const bool turns_packets = is_intermesh_router || is_intramesh_router_on_edge;
        constexpr bool east_west = MY_DIR == eth_chan_directions::EAST || MY_DIR == eth_chan_directions::WEST;
        constexpr auto directions = fwd_dirs<MY_DIR>();
        std::uint32_t live = 0;
        for (std::size_t entry = 0; entry < entry_count && entry < directions.size(); entry++) {
            const auto direction = directions[entry];
            const bool is_north_south =
                direction == eth_chan_directions::NORTH || direction == eth_chan_directions::SOUTH;
            if (!(east_west && !turns_packets && is_north_south)) {
                live |= 1u << static_cast<std::uint32_t>(direction);
            }
        }
        return live;
    }

    // live_downstreams<FACING>, for code that knows the facing only at run time (host-side)
    static constexpr uint32_t live_downstreams(
        eth_chan_directions facing,
        size_t downstream_count,
        bool is_intermesh_router,
        bool is_intramesh_router_on_edge) {
        switch (facing) {
            case eth_chan_directions::EAST:
                return live_downstreams<eth_chan_directions::EAST>(
                    downstream_count, is_intermesh_router, is_intramesh_router_on_edge);
            case eth_chan_directions::WEST:
                return live_downstreams<eth_chan_directions::WEST>(
                    downstream_count, is_intermesh_router, is_intramesh_router_on_edge);
            case eth_chan_directions::NORTH:
                return live_downstreams<eth_chan_directions::NORTH>(
                    downstream_count, is_intermesh_router, is_intramesh_router_on_edge);
            case eth_chan_directions::SOUTH:
                return live_downstreams<eth_chan_directions::SOUTH>(
                    downstream_count, is_intermesh_router, is_intramesh_router_on_edge);
            case eth_chan_directions::Z:
                return live_downstreams<eth_chan_directions::Z>(
                    downstream_count, is_intermesh_router, is_intramesh_router_on_edge);
            default: return 0;
        }
    }

    // This chip is the mesh's exit when the maps say deliver here but the final mesh is elsewhere.
    // Both halves matter: mesh-id inequality alone also matches packets merely transiting the chip.
    static bool action_is_intermesh_exit(std::uint8_t action, std::uint16_t dst_mesh_id, std::uint16_t my_mesh_id) {
        return action == ACTION_LOCAL_DELIVER && dst_mesh_id != my_mesh_id;
    }
};

// Action bits 0..4 must line up with eth_chan_directions (E=0..Z=4): direction -> bit is (1 << dir).
static_assert(
    Routing2DCodec::action_bit(eth_chan_directions::EAST) == Routing2DCodec::ACTION_EAST,
    "2D action-map bit mismatch for EAST");
static_assert(
    Routing2DCodec::action_bit(eth_chan_directions::WEST) == Routing2DCodec::ACTION_WEST,
    "2D action-map bit mismatch for WEST");
static_assert(
    Routing2DCodec::action_bit(eth_chan_directions::NORTH) == Routing2DCodec::ACTION_NORTH,
    "2D action-map bit mismatch for NORTH");
static_assert(
    Routing2DCodec::action_bit(eth_chan_directions::SOUTH) == Routing2DCodec::ACTION_SOUTH,
    "2D action-map bit mismatch for SOUTH");
static_assert(
    Routing2DCodec::action_bit(eth_chan_directions::Z) == Routing2DCodec::ACTION_Z, "2D action-map bit mismatch for Z");
static_assert(
    Routing2DCodec::table_bytes(64) + Routing2DCodec::table_bytes(4) == Routing2DCodec::ACTION_VECTOR_CAPACITY_BYTES &&
        Routing2DCodec::MCAST_TREE_EDGE_BYTES *
                (Routing2DCodec::mcast_tree_edge_count(64) + Routing2DCodec::mcast_tree_edge_count(4)) ==
            Routing2DCodec::MCAST_TREE_CAPACITY_BYTES,
    "The 64x4 maximum must fill both fixed route-table regions exactly");
static_assert(
    Routing2DCodec::table_bytes(4) + Routing2DCodec::table_bytes(64) == Routing2DCodec::ACTION_VECTOR_CAPACITY_BYTES &&
        Routing2DCodec::MCAST_TREE_EDGE_BYTES *
                (Routing2DCodec::mcast_tree_edge_count(4) + Routing2DCodec::mcast_tree_edge_count(64)) ==
            Routing2DCodec::MCAST_TREE_CAPACITY_BYTES,
    "The 4x64 maximum must fill both fixed route-table regions exactly");

#if defined(KERNEL_BUILD) || defined(FW_BUILD)
// What the device build knows about 2D routing at compile time. The answers hold with or without
// express links; express is one input. FabricContext injects FABRIC_EXPRESS_ENABLED together with
// FABRIC_EXPRESS_AXIS (0 = N/S, 1 = E/W) when any locally bound mesh declares express links; neither
// is defined without express routing. Device-only: host code must query the ControlPlane, never
// this struct.
struct Fabric2DRoutingConfig {
#if defined(FABRIC_EXPRESS_ENABLED)
#if !defined(FABRIC_EXPRESS_AXIS)
#error "FABRIC_EXPRESS_ENABLED requires FABRIC_EXPRESS_AXIS"
#endif
    static constexpr bool EXPRESS_ENABLED = true;
    static_assert(FABRIC_EXPRESS_AXIS <= 1, "FABRIC_EXPRESS_AXIS must be 0 (N/S) or 1 (E/W)");
    static constexpr Fabric2DAxis EXPRESS_AXIS = static_cast<Fabric2DAxis>(FABRIC_EXPRESS_AXIS);
#elif defined(FABRIC_EXPRESS_AXIS)
#error "FABRIC_EXPRESS_AXIS requires FABRIC_EXPRESS_ENABLED"
#else
    static constexpr bool EXPRESS_ENABLED = false;
    static constexpr Fabric2DAxis EXPRESS_AXIS = Fabric2DAxis::Y;  // meaningless when !EXPRESS_ENABLED
#endif

    // True when express chords run along `axis` in this build.
    static constexpr bool express_on(Fabric2DAxis axis) { return EXPRESS_ENABLED && axis == EXPRESS_AXIS; }

    // Router-facing decode for this build. A chord arrives moving along the express axis, so a
    // Z-facing router decodes like the cardinal routers on that axis; which axis that is stays
    // internal to this struct, and callers name only their facing. (When express is disabled
    // EXPRESS_AXIS reads Y above, which reproduces the plain-mesh decode.)
    template <eth_chan_directions MY_DIR>
    static std::uint8_t decode_action(
        const volatile std::uint8_t* route_buffer, std::uint32_t local_y, std::uint32_t local_x, std::uint32_t y_size) {
        return Routing2DCodec::decode_action<MY_DIR, EXPRESS_AXIS>(route_buffer, local_y, local_x, y_size);
    }

    // The one-hot action bits that travel on the given axis; Z joins the express axis.
    static constexpr std::uint8_t axis_actions(Fabric2DAxis axis) {
        return Routing2DCodec::cardinal_actions(axis) | (express_on(axis) ? Routing2DCodec::ACTION_Z : 0);
    }

    // Routing2DCodec::widen with Z masked off the axis that carries no chords in this build. The
    // mask folds at compile time, so the inactive axis's CODE_Z can never reach a packet map.
    static constexpr std::uint8_t widen(Fabric2DAxis axis, std::uint8_t code) {
        return Routing2DCodec::widen(axis, code) & axis_actions(axis);
    }

    // Routing2DCodec::widen_packed_byte with this build's express policy, as widen above.
    __attribute__((always_inline)) static constexpr uint32_t widen_packed_byte(Fabric2DAxis axis, uint8_t packed) {
        return Routing2DCodec::widen_packed_byte(axis, packed, express_on(axis));
    }
};
#endif

// ============================================================================
// 2D action-map multicast encode
// ============================================================================
// Shared by the worker producer and host validation so both run identical arithmetic. No STL, no
// allocation, and no Z-neighbor lookup, since a reverse-tree edge carries both endpoints and the
// parent's command.

// A set of rows of one axis (at most 64), one bit per row: rows 0-31 in `lo`, rows 32-63 in `hi`. Ranges of rows are
// built from masks, and the encoder needs no per-row array of its own.
struct McastRowSet {
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;

    constexpr bool test(std::uint32_t row) const { return ((row < 32 ? lo : hi) >> (row & 31)) & 1u; }
    constexpr void set(std::uint32_t row) {
        if (row < 32) {
            lo |= 1u << row;
        } else {
            hi |= 1u << (row - 32);
        }
    }
    constexpr void merge(McastRowSet other) {
        lo |= other.lo;
        hi |= other.hi;
    }
    constexpr void clear(std::uint32_t row) {
        if (row < 32) {
            lo &= ~(1u << row);
        } else {
            hi &= ~(1u << (row - 32));
        }
    }
    constexpr McastRowSet minus(McastRowSet other) const { return McastRowSet{lo & ~other.lo, hi & ~other.hi}; }
    // Rows 0 .. n - 1 (n <= 64). Each word gets its own 32-bit mask: a 64-bit shift by a variable is a long sequence
    // on RV32.
    static constexpr McastRowSet rows_before(std::uint32_t n) {
        const std::uint32_t lo_mask = n >= 32 ? ~0u : (1u << n) - 1u;
        std::uint32_t hi_mask = 0u;
        if (n > 32) {
            hi_mask = n >= 64 ? ~0u : (1u << (n - 32)) - 1u;
        }
        return McastRowSet{lo_mask, hi_mask};
    }
    // `count` rows from `first` on (first < axis_len, count < axis_len), continuing at row 0 after row axis_len - 1.
    static constexpr McastRowSet wrapping_range(std::uint32_t axis_len, std::uint32_t first, std::uint32_t count) {
        const std::uint32_t end = first + count;
        if (end <= axis_len) {
            return rows_before(end).minus(rows_before(first));  // first .. end - 1
        }
        McastRowSet rows = rows_before(end - axis_len);               // 0 .. the last row after the wrap
        rows.merge(rows_before(axis_len).minus(rows_before(first)));  // first .. axis_len - 1
        return rows;
    }
};

// Calls f(row) for each row of `rows`, in increasing order.
template <typename F>
inline void mcast_for_each_row(McastRowSet rows, F&& f) {
    std::uint32_t bits = rows.lo;
    for (std::uint32_t row = 0; bits != 0; ++row, bits >>= 1) {
        if (bits & 1u) {
            f(row);
        }
    }
    bits = rows.hi;
    for (std::uint32_t row = 32; bits != 0; ++row, bits >>= 1) {
        if (bits & 1u) {
            f(row);
        }
    }
}

// The rows reached by two walks from `root` around a ring of axis_len rows: dec_hops steps toward decreasing rows
// (north or west) and inc_hops toward increasing rows. Only a walk of axis_len steps or more comes back to the root.
constexpr McastRowSet mcast_rows_reached(
    std::uint32_t axis_len, std::uint32_t root, std::uint32_t dec_hops, std::uint32_t inc_hops) {
    if (dec_hops == 0 && inc_hops == 0) {  // shortcut: the arc below would be the root alone, then cleared
        return McastRowSet{};
    }
    if (dec_hops >= axis_len || inc_hops >= axis_len) {
        return McastRowSet::rows_before(axis_len);  // a walk goes all the way round: every row, the root too
    }
    // The walks cover one arc from root - dec_hops to root + inc_hops. If they meet, it spans the ring.
    // Neither walk returns to the root, so exclude it from the result.
    McastRowSet rows = McastRowSet::rows_before(axis_len);
    if (dec_hops + inc_hops + 1 < axis_len) {
        const std::uint32_t first = root >= dec_hops ? root - dec_hops : root + axis_len - dec_hops;
        rows = McastRowSet::wrapping_range(axis_len, first, dec_hops + inc_hops + 1);
    }
    rows.clear(root);
    return rows;
}

// Default reader for host buffers and other callers that cannot promise halfword alignment.
struct McastTreeEdgeByteReader {
    static std::uint16_t get(const std::uint8_t* region, std::uint32_t index) {
        return Routing2DCodec::get_mcast_tree_edge(region, index);
    }
};

// True when this axis's tree contains a transit chord, i.e. the mesh's express links run along it.
// A chord is a real second output of one branch and must stay on the canonical tree.
template <typename EdgeReader>
inline bool mcast_axis_has_transit_chord(const std::uint8_t* tree_region, std::uint32_t axis_len) {
    const std::uint32_t edge_count = Routing2DCodec::mcast_tree_edge_count(axis_len);
    for (std::uint32_t i = 0; i < edge_count; ++i) {
        const std::uint16_t edge = EdgeReader::get(tree_region, i);
        if (Routing2DCodec::mcast_edge_output(edge) == Routing2DCodec::CODE_Z) {
            return true;
        }
    }
    return false;
}

// Straight modular walk of `num_hops` in one direction. `decreasing` is north or west.
// The canonical tree cannot represent the even-ring tie chip on the decreasing side: at distance
// axis/2 it always steps toward increasing coordinates, so pruning that tree ORs the opposite
// direction onto the root. A single connection can inject only one eth output, and the hop count
// means "walk this way".
// Marks each row the walk steps out of with direction_bit, starting at the root, and returns the rows it reaches. A
// step back onto the root (a full cycle) only delivers, so at most axis_len - 1 rows are marked.
inline McastRowSet mcast_walk_direction(
    std::uint8_t* out_actions,
    std::uint32_t axis_len,
    std::uint32_t root,
    std::uint32_t num_hops,
    bool decreasing,
    std::uint8_t direction_bit) {
    const std::uint32_t rows_to_mark = num_hops < axis_len - 1 ? num_hops : axis_len - 1;
    std::uint32_t row = root;
    for (std::uint32_t j = 0; j < rows_to_mark; ++j) {
        out_actions[row] |= direction_bit;
        if (decreasing) {
            row = row == 0 ? axis_len - 1 : row - 1;
        } else {
            row = row + 1 == axis_len ? 0 : row + 1;
        }
    }
    return decreasing ? mcast_rows_reached(axis_len, root, num_hops, 0)
                      : mcast_rows_reached(axis_len, root, 0, num_hops);
}

// One axis of the reverse pass. Edges are stored descendants before ancestors, so selecting a needed
// child marks its parent in time for the parent's edge later in this same pass. `needed` therefore
// grows from requested targets to include every transit parent. LOCAL_DELIVER is added separately
// because a row can be needed purely for transit.
template <typename EdgeReader>
inline void mcast_prune_axis(
    std::uint8_t* out_actions,
    const std::uint8_t* tree_region,
    std::uint32_t axis_len,
    McastRowSet needed,
    Fabric2DAxis axis) {
    const std::uint32_t edge_count = Routing2DCodec::mcast_tree_edge_count(axis_len);
    for (std::uint32_t i = 0; i < edge_count; ++i) {
        const std::uint16_t edge = EdgeReader::get(tree_region, i);
        const std::uint32_t child = static_cast<std::uint32_t>(Routing2DCodec::mcast_edge_child(edge));
        if (!needed.test(child)) {
            continue;
        }
        const std::uint32_t parent = static_cast<std::uint32_t>(Routing2DCodec::mcast_edge_parent(edge));
        const auto code = Routing2DCodec::mcast_edge_output(edge);
        out_actions[parent] |= Routing2DCodec::mcast_edge_action(axis, code);
        needed.set(parent);
    }
}

// Fills route_buffer[0..y_size) with route_buffer_y and route_buffer[y_size..y_size+x_size) with
// route_buffer_x, from this chip's fixed multicast-tree region.
//
//   anchor_{y,x}   the chip the client's N/S/E/W extents are measured from
//   encode_root_x  the column where path tracing begins
//
// These are the same chip for a worker sending inside its own mesh (the overload below), and differ at
// a destination-mesh landing. No encode_root_y is needed, since the Y tree is already rooted there.
//
// N walks toward decreasing y and S toward increasing y, both modular, so an extent that wraps the ring
// is legal rather than clamped.
//
// Encoding proceeds in four stages: convert extents to X/Y target bitmaps; prune the X tree and mark
// X delivery columns; prune the Y tree; then copy the encode-root X teeth/delivery onto each target Y
// row. The last step lets an N/S/Z-facing router deliver and branch into X from one nonzero Y action;
// subsequent E/W-facing routers consume the X map directly.
//
// A chordless axis requested in only one direction skips that prune and walks the requested way
// instead. On an even ring, axis/2 hops against the canonical tie-break (north or west) includes the
// opposite chip, whose tree parent is the other cardinal, so the root action becomes N|S or E|W.
// fabric_set_mcast_route injects one connection and rejects that. Both directions, and any axis that
// contains a Z edge, stay on the tree: a transit chord is a real second output.
template <typename EdgeReader = McastTreeEdgeByteReader>
inline void encode_2d_mcast_maps(
    std::uint8_t* route_buffer,
    const std::uint8_t* mcast_trees,
    std::uint32_t y_size,
    std::uint32_t x_size,
    std::uint32_t anchor_y,
    std::uint32_t anchor_x,
    std::uint32_t encode_root_x,
    std::uint32_t n_hops,
    std::uint32_t s_hops,
    std::uint32_t e_hops,
    std::uint32_t w_hops) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
    ASSERT(y_size != 1 || (n_hops == 0 && s_hops == 0));
    ASSERT(x_size != 1 || (e_hops == 0 && w_hops == 0));
#endif

    const std::uint32_t root_y = anchor_y;
    const std::uint32_t root_x = anchor_x;
    std::uint8_t* out_y = route_buffer;
    std::uint8_t* out_x = route_buffer + y_size;
    for (std::uint32_t i = 0; i < y_size + x_size; ++i) {
        route_buffer[i] = 0;
    }

    const std::uint8_t* tree_y = mcast_trees;
    const std::uint8_t* tree_x = mcast_trees + Routing2DCodec::mcast_tree_x_offset(y_size);
    const bool y_one_direction = (n_hops == 0) != (s_hops == 0);
    const bool x_one_direction = (e_hops == 0) != (w_hops == 0);
    const bool y_directional =
        y_one_direction && y_size > 1 && !mcast_axis_has_transit_chord<EdgeReader>(tree_y, y_size);
    const bool x_directional =
        x_one_direction && x_size > 1 && !mcast_axis_has_transit_chord<EdgeReader>(tree_x, x_size);

    // Targets: the rows each axis's request reaches. A one-direction request on a chordless axis walks; otherwise the
    // reverse tree below selects the transit rows.
    McastRowSet y_targets;
    if (n_hops == 0 && s_hops == 0) {
        y_targets.set(root_y);  // with no Y extent the anchor row alone carries the X branches
    } else if (y_directional) {
        y_targets =
            n_hops != 0
                ? mcast_walk_direction(out_y, y_size, root_y, n_hops, /*decreasing=*/true, Routing2DCodec::ACTION_NORTH)
                : mcast_walk_direction(
                      out_y, y_size, root_y, s_hops, /*decreasing=*/false, Routing2DCodec::ACTION_SOUTH);
    } else {
        y_targets = mcast_rows_reached(y_size, root_y, n_hops, s_hops);
    }

    McastRowSet x_targets;
    if (x_directional) {
        x_targets = w_hops != 0 ? mcast_walk_direction(
                                      out_x, x_size, root_x, w_hops, /*decreasing=*/true, Routing2DCodec::ACTION_WEST)
                                : mcast_walk_direction(
                                      out_x, x_size, root_x, e_hops, /*decreasing=*/false, Routing2DCodec::ACTION_EAST);
    } else {
        x_targets = mcast_rows_reached(x_size, root_x, w_hops, e_hops);
    }
    // The anchor column is always a target: the spine rows deliver, not merely forward.
    x_targets.set(root_x);

    if (!x_directional) {
        mcast_prune_axis<EdgeReader>(out_x, tree_x, x_size, x_targets, Fabric2DAxis::X);
    }
    mcast_for_each_row(x_targets, [&](std::uint32_t x) { out_x[x] |= Routing2DCodec::ACTION_LOCAL_DELIVER; });

    if (!y_directional) {
        mcast_prune_axis<EdgeReader>(out_y, tree_y, y_size, y_targets, Fabric2DAxis::Y);
    }

    // Every target row carries the encode root column's X teeth (E/W, plus Z when the chords run along
    // X), and delivers only if that column is itself a target. Indexed by encode_root_x rather than the
    // anchor, since the teeth are what this chip has to launch.
    const std::uint8_t x_root_action = out_x[encode_root_x];
    const std::uint8_t teeth =
        x_root_action & (Routing2DCodec::ACTION_EAST | Routing2DCodec::ACTION_WEST | Routing2DCodec::ACTION_Z);
    const std::uint8_t deliver = x_root_action & Routing2DCodec::ACTION_LOCAL_DELIVER;
    mcast_for_each_row(y_targets, [&](std::uint32_t y) { out_y[y] |= teeth | deliver; });
}

// Same-mesh source, where the anchor and the encode root are the same chip.
template <typename EdgeReader = McastTreeEdgeByteReader>
inline void encode_2d_mcast_maps(
    std::uint8_t* route_buffer,
    const std::uint8_t* mcast_trees,
    std::uint32_t y_size,
    std::uint32_t x_size,
    std::uint32_t root_y,
    std::uint32_t root_x,
    std::uint32_t n_hops,
    std::uint32_t s_hops,
    std::uint32_t e_hops,
    std::uint32_t w_hops) {
    encode_2d_mcast_maps<EdgeReader>(
        route_buffer, mcast_trees, y_size, x_size, root_y, root_x, root_x, n_hops, s_hops, e_hops, w_hops);
}

// FWD_DIRS slot order: base {E, W, N, S, Z} with the self direction removed.
static_assert(
    Routing2DCodec::fwd_dirs<eth_chan_directions::NORTH>()[0] == eth_chan_directions::EAST &&
        Routing2DCodec::fwd_dirs<eth_chan_directions::NORTH>()[1] == eth_chan_directions::WEST &&
        Routing2DCodec::fwd_dirs<eth_chan_directions::NORTH>()[2] == eth_chan_directions::SOUTH &&
        Routing2DCodec::fwd_dirs<eth_chan_directions::NORTH>()[3] == eth_chan_directions::Z,
    "fwd_dirs<NORTH> must be {E, W, S, Z}");
static_assert(
    Routing2DCodec::fwd_dirs<eth_chan_directions::EAST>()[0] == eth_chan_directions::WEST &&
        Routing2DCodec::fwd_dirs<eth_chan_directions::EAST>()[3] == eth_chan_directions::Z,
    "fwd_dirs<EAST> must be {W, N, S, Z}");
static_assert(
    Routing2DCodec::fwd_dirs<eth_chan_directions::Z>()[0] == eth_chan_directions::EAST &&
        Routing2DCodec::fwd_dirs<eth_chan_directions::Z>()[1] == eth_chan_directions::WEST &&
        Routing2DCodec::fwd_dirs<eth_chan_directions::Z>()[2] == eth_chan_directions::NORTH &&
        Routing2DCodec::fwd_dirs<eth_chan_directions::Z>()[3] == eth_chan_directions::SOUTH,
    "fwd_dirs<Z> must be {E, W, N, S}");
static_assert(
    Routing2DCodec::fwd_dirs<eth_chan_directions::SOUTH>()[2] == eth_chan_directions::NORTH &&
        Routing2DCodec::fwd_dirs<eth_chan_directions::WEST>()[1] == eth_chan_directions::NORTH,
    "fwd_dirs<SOUTH>/<WEST> must exclude the self direction in slot order");

// Centralized routing encoding functions (stateless, buffer-based primitives)
namespace routing_encoding {

//=============================================================================
// 1D Routing Encoders
//=============================================================================
// A 1D route gives each hop a FIELD_WIDTH-bit HopAction field, consumed by the routers LSB first. Its routing word w
// holds the fields of hops 16w .. 16w + 15 (BASE_HOPS per word), hop 16w in the low bits; hops past the route have no
// field (0). Unicast1DRoute and Multicast1DRoute give a route word by word: encode_1d_unicast and encode_1d_multicast
// write its words to a buffer, and LowLatencyPacketHeaderT's to_chip_unicast and to_chip_multicast store them into the
// packet's routing fields.

/**
 * 1D unicast route of num_hops hops (0 = self-route, no fields):
 *   - FORWARD_ONLY (0b10) at hops 0 .. num_hops - 2
 *   - WRITE_ONLY (0b01) at hop num_hops - 1
 *
 * Example: num_hops = 3
 *   Hop 0 (bits 0-1): FORWARD_ONLY = 0b10
 *   Hop 1 (bits 2-3): FORWARD_ONLY = 0b10
 *   Hop 2 (bits 4-5): WRITE_ONLY = 0b01
 *   word(0) = 0b01'10'10 = 0x1A, later words 0
 */
struct Unicast1DRoute {
    uint32_t num_hops;

    __attribute__((always_inline)) constexpr uint32_t word(uint32_t w) const {
        using LowLatencyFields = RoutingFieldsConstants::LowLatency;
        // The word of a route that writes at the word's last hop: WRITE_ONLY in the top field, FORWARD_ONLY below.
        constexpr uint32_t WRITES_AT_LAST_HOP =
            (LowLatencyFields::WRITE_ONLY << (LowLatencyFields::FIELD_WIDTH * (LowLatencyFields::BASE_HOPS - 1))) |
            (LowLatencyFields::FWD_ONLY_FIELD >> LowLatencyFields::FIELD_WIDTH);
        const uint32_t word_first = w * LowLatencyFields::BASE_HOPS;
        if (num_hops <= word_first) {
            return 0;  // the route ends before this word
        }
        if (num_hops > word_first + LowLatencyFields::BASE_HOPS) {
            return LowLatencyFields::FWD_ONLY_FIELD;  // the route writes after this word
        }
        // The route writes at this word's hop num_hops - 1: shift the fields of the hops after it out of the top.
        const uint32_t hops_after_write = word_first + LowLatencyFields::BASE_HOPS - num_hops;
        return WRITES_AT_LAST_HOP >> (hops_after_write * LowLatencyFields::FIELD_WIDTH);
    }
};

/**
 * 1D multicast route: writes to range_hops chips, the first start_hop hops away (start_hop counts from 1):
 *   - FORWARD_ONLY (0b10) before the range
 *   - WRITE_AND_FORWARD (0b11) within it
 *   - WRITE_ONLY (0b01) at its last hop
 *
 * Example: starting 3 hops away, multicasting to 2 chips (start_hop=3, range_hops=2)
 *   Hop 0 (bits 0-1): FORWARD_ONLY = 0b10
 *   Hop 1 (bits 2-3): FORWARD_ONLY = 0b10
 *   Hop 2 (bits 4-5): WRITE_AND_FORWARD = 0b11 (start of multicast range)
 *   Hop 3 (bits 6-7): WRITE_ONLY = 0b01 (end of range)
 *   word(0) = 0b01'11'10'10 = 0x7A, later words 0
 */
struct Multicast1DRoute {
    uint32_t start_hop;
    uint32_t range_hops;

    __attribute__((always_inline)) constexpr uint32_t word(uint32_t w) const {
        using LowLatencyFields = RoutingFieldsConstants::LowLatency;
        // Hops count from 0 here (start_hop counts from 1); signed, since last_hop is negative for an empty route. The
        // fields by hop:
        //   hops 0 .. forward_end - 1          FORWARD_ONLY
        //   hops forward_end .. last_hop - 1   WRITE_AND_FORWARD
        //   hop last_hop                       WRITE_ONLY, ORed onto the field there (with range_hops == 0, last_hop is
        //                                      the last FORWARD_ONLY hop, so its field is 0b11)
        const int last_hop = static_cast<int>(start_hop + range_hops) - 2;
        const int forward_end = static_cast<int>(start_hop) - 1;
        const int word_first = static_cast<int>(w * LowLatencyFields::BASE_HOPS);
        const int word_last = word_first + static_cast<int>(LowLatencyFields::BASE_HOPS) - 1;
        if (last_hop < word_first) {
            return 0;  // the route ends before this word
        }
        // Forwarding hops only: the range starts after this word, and last_hop (with range_hops == 0, the last
        // forwarding hop) lies after it too.
        if (forward_end > word_last && last_hop > word_last) {
            return LowLatencyFields::FWD_ONLY_FIELD;
        }
        // This word's hops before last_hop write and forward (WRITE_AND_FORWARD is 0b11, both bits of its field), and
        // those before forward_end, if any, only forward.
        const uint32_t before_last_hop = hops_before(last_hop, word_first);
        uint32_t word = fields_below(before_last_hop);
        if (forward_end > word_first) {
            const uint32_t forward_only_hops = fields_below(hops_before(forward_end, word_first));
            word = (LowLatencyFields::FWD_ONLY_FIELD & forward_only_hops) | (word & ~forward_only_hops);
        }
        // last_hop's WRITE_ONLY, ORed as above; none when last_hop lies after this word
        return word | low_bit_of_field(before_last_hop);
    }

private:
    // How many hops of the word starting at hop word_first lie before `hop` (hop >= word_first): 0 .. 16.
    __attribute__((always_inline)) static constexpr uint32_t hops_before(int hop, int word_first) {
        const uint32_t n = static_cast<uint32_t>(hop - word_first);
        return n < RoutingFieldsConstants::LowLatency::BASE_HOPS ? n : RoutingFieldsConstants::LowLatency::BASE_HOPS;
    }
    // The low bit of field n (0 .. 16), WRITE_ONLY there; 0 for n == 16, the field after the word. Two shifts by n,
    // FIELD_WIDTH * n in all, so that each stays below 32.
    __attribute__((always_inline)) static constexpr uint32_t low_bit_of_field(uint32_t n) {
        static_assert(RoutingFieldsConstants::LowLatency::FIELD_WIDTH == 2);
        return 1u << n << n;
    }
    // Both bits of fields 0 .. n - 1 (n = 0 .. 16).
    __attribute__((always_inline)) static constexpr uint32_t fields_below(uint32_t n) {
        return low_bit_of_field(n) - 1u;
    }
};

/**
 * Writes words 0 .. num_words - 1 of the unicast route of num_hops hops (Unicast1DRoute) to buffer: buffer[0] for the
 * packet's value, buffer[1 ..] for its route_buffer.
 */
inline void encode_1d_unicast(uint8_t num_hops, uint32_t* buffer, uint32_t num_words) {
    const Unicast1DRoute route{num_hops};
    for (uint32_t w = 0; w < num_words; w++) {
        buffer[w] = route.word(w);
    }
}

/**
 * Writes words 0 .. num_words - 1 of the multicast route (start_hop, range_hops) (Multicast1DRoute) to buffer.
 */
inline void encode_1d_multicast(uint8_t start_hop, uint8_t range_hops, uint32_t* buffer, uint32_t num_words) {
    const Multicast1DRoute route{start_hop, range_hops};
    for (uint32_t w = 0; w < num_words; w++) {
        buffer[w] = route.word(w);
    }
}

/**
 * Canonical 1D sparse multicast routing pattern encoder
 *
 * Generates bit pattern for multicast routing based on a supplied hop mask
 * Each bit in the hop mask represents a single hop in the target direction
 * If the bit is 1, the router will perform the WRITE operation at that hop.
 * If the bit is 0, the router will simply forward the packet to the next hop.
 * This continues until the last set bit, which will perform a WRITE operation and not forward the packet any further.
 * For instance, a hop mask of 0b1010 means that devices 2 and 4 hops away from sender will have the data written to
 * them. This function converts the hop mask into a fabric multicast packet header routing field, following the 2-bit
 * encoding shown in Multicast1DRoute.
 *
 * @param hop_mask Bitmask of hops to write. Currently only supports uint16_t, tracked in #36581
 * @param buffer Output buffer (uint32_t, will be expanded into array in future, tracked in #36581)
 *
 * Example: hop mask 0b1010 would be converted into the following routing fields:
 *   - Hop 0 (0): FORWARD_ONLY (0b10)
 *   - Hop 1 (1): WRITE_AND_FORWARD (0b11)
 *   - Hop 2 (0): FORWARD_ONLY (0b10)
 *   - Hop 3 (1): WRITE_ONLY (0b01)
 *   Resulting routing field: 0b01'10'11'10
 *
 * Router consumes fields LSB-first (hop 0 at bits 0-1, hop 1 at bits 2-3, etc.)
 */
template <typename HopMaskType>
inline void encode_1d_sparse_multicast(HopMaskType hop_mask, uint32_t& buffer) {
    using LowLatencyFields = RoutingFieldsConstants::LowLatency;

// Currently, hop_mask must be an unsigned integer and currently only supports uint16_t, tracked in #36581
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
    ASSERT(std::is_unsigned_v<HopMaskType> && (sizeof(HopMaskType) == sizeof(uint16_t)));
#endif

    auto set_hop_field = [&](uint32_t hop_index, uint32_t field_value) {
        const uint32_t bit_pos = (hop_index % LowLatencyFields::BASE_HOPS) * LowLatencyFields::FIELD_WIDTH;
        buffer |= (field_value << bit_pos);
    };

#if defined(KERNEL_BUILD) || defined(FW_BUILD)
    ASSERT(hop_mask > 0);
#endif

    buffer = 0;
    uint32_t hop_index = 0;
    // Treat hop_mask like a shift register, checking LSB each time
    while (hop_mask > 0) {
        // Case 1: We've arrived at the last hop. Write and stop.
        if (hop_mask == 1) {
            set_hop_field(hop_index, LowLatencyFields::WRITE_ONLY);
        }
        // Case 2: This hop involves a write operation. Write and forward.
        else if (hop_mask & 1) {
            set_hop_field(hop_index, LowLatencyFields::WRITE_AND_FORWARD);
        }
        // Case 3: This hop does not involve a write operation. Forward only.
        else {
            set_hop_field(hop_index, LowLatencyFields::FORWARD_ONLY);
        }
        hop_index++;
        hop_mask >>= 1;
    }
}

}  // namespace routing_encoding

// ============================================================================

// Number of routing table entries (destinations), not hops.
// For 4×64 mesh: 64 entries, each storing a route up to 63 hops long.
static const uint16_t MAX_CHIPS_LOWLAT_1D = 64;
// Size of each routing table entry in bytes
static const uint16_t SINGLE_ROUTE_SIZE_1D = 16;  // 4 words for 64 hops: base + 3 extension words

// 1D routing-path table. `dim` remains for existing call sites but is constrained to 1; 2D uses
// route_table_2d_t.
template <uint8_t dim, bool compressed>
struct __attribute__((packed)) intra_mesh_routing_path_t {
    static_assert(dim == 1, "intra_mesh_routing_path_t is 1D only; 2D uses route_table_2d_t");

    // Compressed 1D needs no table at all: the hop count the caller passes *is* the compressed form,
    // and the routing word is generated arithmetically (decode_route_to_buffer_by_hops).
    static const uint16_t COMPRESSED_ROUTE_SIZE_1D = 0;

    static constexpr uint16_t MAX_CHIPS_LOWLAT = MAX_CHIPS_LOWLAT_1D;
    static constexpr uint16_t COMPRESSED_ROUTE_SIZE = COMPRESSED_ROUTE_SIZE_1D;
    static constexpr uint16_t UNCOMPRESSED_ROUTE_SIZE = SINGLE_ROUTE_SIZE_1D;
    static constexpr uint16_t SINGLE_ROUTE_SIZE = compressed ? COMPRESSED_ROUTE_SIZE : UNCOMPRESSED_ROUTE_SIZE;

    std::conditional_t<
        !compressed,
        std::uint8_t[MAX_CHIPS_LOWLAT * SINGLE_ROUTE_SIZE],  // raw table
        std::uint8_t[0]>                                     // compressed: no table
        paths = {};

#if !defined(KERNEL_BUILD) && !defined(FW_BUILD)
    // Routing calculation methods
    void calculate_chip_to_all_routing_fields(
        const ControlPlane& control_plane, const FabricNodeId& src_fabric_node_id, uint16_t num_chips);
#else
    // Device-side methods (declared here, implemented in fabric_routing_path_interface.h):
    inline bool decode_route_to_buffer(
        uint16_t dst_chip_id, volatile uint8_t* out_route_buffer, bool prepend_one_hop = false) const;
#endif
};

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

static_assert(sizeof(fabric_connection_info_t) == 24, "Struct size mismatch!");
// NOTE: This assertion can be removed once "non device-init fabric"
//       is completely removed
static_assert(sizeof(fabric_connection_info_t) % 4 == 0, "Struct size must be 4-byte aligned");

struct fabric_aligned_connection_info_t {
    // 16-byte aligned semaphore address for flow control
    uint32_t worker_flow_control_semaphore;
    uint32_t padding_0[3];
};

struct tensix_fabric_connections_l1_info_t {
    static constexpr uint8_t MAX_FABRIC_ENDPOINTS = 16;
    // Each index corresponds to ethernet channel index
    fabric_connection_info_t read_only[MAX_FABRIC_ENDPOINTS];
    uint32_t valid_connections_mask;  // bit mask indicating which connections are valid
    uint32_t padding_0[3];            // pad to 16-byte alignment
    fabric_aligned_connection_info_t read_write[MAX_FABRIC_ENDPOINTS];
};

enum class RouterCommand : std::uint32_t {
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

    // template <bool ENABLE_RISC_CPU_DATA_CACHE>
    bool is_non_run_command_pending() const {
        // router_invalidate_l1_cache<ENABLE_RISC_CPU_DATA_CACHE>();
        return command != RouterCommand::RUN;
    }
};

// An inter-domain router's control block and its command and state codes: defined in the HAL codegen schema
// (fabric_telemetry_msgs.h), from which the host takes the block's size and field offsets.
using ::InterDomainCommand;
using ::InterDomainRouterControl;
using ::InterDomainState;

// The low 8 bits encode the command. Each host request increments the upper 24 bits modulo 2^24.
constexpr InterDomainCommand inter_domain_command_of(std::uint32_t request) {
    return static_cast<InterDomainCommand>(request & 0xFFu);
}
constexpr std::uint32_t inter_domain_request_number(std::uint32_t request) { return request >> 8; }
constexpr std::uint32_t next_inter_domain_request(std::uint32_t previous_request, InterDomainCommand command) {
    return ((inter_domain_request_number(previous_request) + 1) << 8) | static_cast<std::uint32_t>(command);
}
// Acknowledgment covers the entire request word so consecutive commands may use the same opcode.
constexpr bool inter_domain_request_pending(std::uint32_t command, std::uint32_t command_ack) {
    return command != command_ack;
}

// Checks the live mailbox for the nonzero connection ID before and after committed() checks its RX queue.
template <typename Mailbox, typename Committed>
inline bool inter_domain_connection_id_landed(Mailbox* mailbox, std::uint32_t connection_id, Committed committed) {
    return connection_id != 0 && *mailbox == connection_id && committed() && *mailbox == connection_id;
}

static_assert(sizeof(InterDomainRouterControl) == 128);
static_assert(offsetof(InterDomainRouterControl, refused_packets) == 112);
static_assert(offsetof(InterDomainRouterControl, oversized_drops) == 116);
static_assert(offsetof(InterDomainRouterControl, connection_id) == 124);
static_assert(offsetof(InterDomainRouterControl, command) == 0);
static_assert(offsetof(InterDomainRouterControl, command_ack) == 44);
static_assert(offsetof(InterDomainRouterControl, peer_marker) % 16 == 0);
static_assert(offsetof(InterDomainRouterControl, marker) % 16 == 0);
static_assert(offsetof(InterDomainRouterControl, peer_flag_reserved) == 80);
static_assert(
    offsetof(InterDomainRouterControl, peer_flag) == offsetof(InterDomainRouterControl, peer_flag_reserved) + 4);
static_assert(offsetof(InterDomainRouterControl, split_enabled) == 96);

// Destination-major 2D routing state. Shares its L1 offset with the 1D routing-path table because a
// fabric build uses exactly one routing mode. Regions are fixed-size; rows within action_vectors use
// the live mesh shape [Y,X]:
//   y_vectors: row dst_y at byte offset dst_y * ceil(Y/4), region [0, Y*ceil(Y/4))
//   x_vectors: row dst_x at byte offset dst_x * ceil(X/4), region [Y*ceil(Y/4), Y*ceil(Y/4) + X*ceil(X/4))
// mcast_trees stores this chip's Y tree followed by its X tree.
struct __attribute__((packed)) route_table_2d_t {
    std::uint8_t action_vectors[Routing2DCodec::ACTION_VECTOR_CAPACITY_BYTES];
    std::uint8_t mcast_trees[Routing2DCodec::MCAST_TREE_CAPACITY_BYTES];
};
static_assert(
    sizeof(route_table_2d_t) == Routing2DCodec::ROUTE_TABLE_CAPACITY_BYTES,
    "2D route table must match its L1 capacity");
static_assert(
    offsetof(route_table_2d_t, mcast_trees) == Routing2DCodec::ACTION_VECTOR_CAPACITY_BYTES,
    "2D multicast trees must follow the fixed action-vector region");
static_assert(
    Routing2DCodec::ACTION_VECTOR_CAPACITY_BYTES % alignof(std::uint32_t) == 0,
    "2D multicast-tree storage must be word aligned");

struct routing_l1_info_t {
    RouterStateManager state_manager{};  // 32 bytes
    uint16_t my_mesh_id = 0;             // Current mesh ID // 2 bytes
    uint16_t my_device_id = 0;           // Current chip ID // 2 bytes
    // First-hop directions are packed at three bits per destination: 256 * 3 / 8 = 96 bytes for
    // intra-mesh routing and 1024 * 3 / 8 = 384 bytes for inter-mesh routing.
    direction_table_t<MAX_MESH_SIZE> intra_mesh_direction_table{};   // 96 bytes
    direction_table_t<MAX_NUM_MESHES> inter_mesh_direction_table{};  // 384 bytes

    // Union overlaps the 1D and 2D routing tables at one offset; a build uses exactly one member.
    // The 2D member stores destination-major action vectors and per-chip multicast trees.
    union {
        intra_mesh_routing_path_t<1, false> routing_path_table_1d;  // 1024 bytes
        route_table_2d_t route_table_2d;                            // 1160 bytes
    };

    std::uint8_t exit_node_table[MAX_NUM_MESHES] = {};  // 1024 bytes
    // This chip's (y, x) coordinates and the global (Y, X) shape of its mesh. Device IDs are row-major:
    // y = id / mesh_x_size, x = id % mesh_x_size. Populated host-side with the rest of the table.
    std::uint8_t my_mesh_coord_y = 0;
    std::uint8_t my_mesh_coord_x = 0;
    std::uint8_t mesh_y_size = 0;
    std::uint8_t mesh_x_size = 0;
};
static_assert(offsetof(routing_l1_info_t, routing_path_table_1d) == 516);
static_assert(
    offsetof(routing_l1_info_t, route_table_2d) % alignof(std::uint32_t) == 0,
    "2D route-table storage must be word aligned for device reverse-tree loads");
static_assert(
    offsetof(routing_l1_info_t, exit_node_table) == 516 + Routing2DCodec::ROUTE_TABLE_CAPACITY_BYTES,
    "exit_node_table must follow the 1160-byte 2D union slot");
static_assert(
    offsetof(routing_l1_info_t, my_mesh_coord_y) == 516 + Routing2DCodec::ROUTE_TABLE_CAPACITY_BYTES + MAX_NUM_MESHES,
    "my_mesh_coord_y must immediately follow exit_node_table");
static_assert(offsetof(routing_l1_info_t, mesh_y_size) == 2702, "mesh_y_size must occupy routing-table tail byte 2");
static_assert(offsetof(routing_l1_info_t, mesh_x_size) == 2703, "mesh_x_size must occupy routing-table tail byte 3");
static_assert(Routing2DCodec::MAX_AXIS_SIZE <= 0xFFu, "2D mesh dimensions must fit in routing_l1_info_t shape fields");
static_assert(offsetof(routing_l1_info_t, state_manager) % 16 == 0);
static_assert(sizeof(routing_l1_info_t) % 16 == 0);

// 64 chips * 16 bytes = 1024
static_assert(
    sizeof(intra_mesh_routing_path_t<1, false>) == 1024,
    "1D uncompressed routing path must be 1024 bytes (64 entries x 16 bytes per route)");

static_assert(sizeof(intra_mesh_routing_path_t<1, true>) == 0, "1D compressed routing path must be 0 bytes");

// Verify total struct size
static_assert(
    sizeof(routing_l1_info_t) == 2704,
    "routing_l1_info_t must be 2704 bytes: base(516) + union(1160) + exit(1024) + coords(2) + shape(2)");

// ============================================================
// Fabric-over-NoC L1 routing table
// ============================================================
// Designed to be used for architectures that use NoC for inter-device communication and a flat (global) AXI address
// scheme: Tensix cores write directly to a remote device's L1 via noc_async_write with a flat 64-bit address. No ERISC
// hop-by-hop routing is required.
//
// flat_addr[mesh][device][noc_x][noc_y] holds the full 64-bit flat address for core
// (noc_x, noc_y) on device `device` in mesh `mesh` at offset 0.  Callers add the
// L1 byte offset before calling noc_async_write.
//
// Budget (MEM_ROUTING_TABLE_SIZE = 2704 bytes):
//   metadata  :  16 bytes
//   flat_addr : MAX_HORIZON_MESHES x MAX_HORIZON_DEVS_PER_MESH x MAX_HORIZON_NOC_X x MAX_HORIZON_NOC_Y x 8
//             =      1     x           56             x         2          x         3          x 8 = 2688 bytes
//   total     : 2704 bytes  (exact fit, zero waste)

struct fabric_flat_address_routing_l1_info_t {
    // ---- metadata: 16 bytes ----
    uint16_t my_mesh_id = 0;    // 2 B
    uint16_t my_device_id = 0;  // 2 B
    uint8_t my_noc_x = 0;       // 1 B
    uint8_t my_noc_y = 0;       // 1 B
    uint8_t mesh_ew_dim = 0;    // 1 B: columns in this mesh (ew)
    uint8_t mesh_ns_dim = 0;    // 1 B: rows in this mesh (ns)
    uint64_t _reserved = 0;     // 8 B (reserved for future offset/window field)
    // ---- routing table: 2688 bytes ----
    uint64_t flat_addr[MAX_HORIZON_MESHES][MAX_HORIZON_DEVS_PER_MESH][MAX_HORIZON_NOC_X][MAX_HORIZON_NOC_Y] = {};
};
// Total: 16 + 1*56*2*3*8 = 2704 bytes

static_assert(
    sizeof(fabric_flat_address_routing_l1_info_t) == 2704, "fabric_flat_address_routing_l1_info_t must be 2704 bytes");
// Multi-mesh not currently supported on Fabric-over-NoC
static_assert(MAX_HORIZON_MESHES == 1, "Multi-mesh not currently supported on Fabric-over-NoC");

static_assert(offsetof(fabric_flat_address_routing_l1_info_t, flat_addr) == 16);
static_assert(sizeof(fabric_flat_address_routing_l1_info_t) % 16 == 0);

// Fabric connection synchronization region in L1
// Used for multi-RISC synchronization when opening fabric connections
// Memory layout: [lock(4) | initialized(4) | connection_object(128) | padding(8)] = 144 bytes
struct fabric_connection_sync_t {
    uint32_t lock;         // Spinlock for mutual exclusion (0 = unlocked, 1 = locked)
    uint32_t initialized;  // Flag indicating if fabric connection has been initialized (0 = not initialized, 1 =
                           // initialized)
    // Connection object storage follows at offset 8 (accessed via address calculation)
};
static_assert(sizeof(fabric_connection_sync_t) == 8, "fabric_connection_sync_t must be 8 bytes");

// Offset to connection object storage within the sync region
static constexpr uint32_t FABRIC_CONNECTION_OBJECT_OFFSET = 8;
// Size reserved for WorkerToFabricEdmSender object (verified by static_assert in tt_fabric_udm_impl.hpp)
static constexpr uint32_t FABRIC_CONNECTION_OBJECT_SIZE = 128;

// ============================================================================
// Virtual channels
// ============================================================================

// The VC that a router's receiver channel on `vc` forwards to.
constexpr std::size_t receiver_channel_forwards_on_vc(std::size_t vc, bool crosses_over_to_vc1) {
    constexpr std::size_t intermesh_vc = 1;
    return crosses_over_to_vc1 ? intermesh_vc : vc;
}

}  // namespace tt::tt_fabric

#if defined(KERNEL_BUILD) || defined(FW_BUILD)

#if defined(COMPILE_FOR_ERISC)
#define ROUTING_PATH_BASE_1D MEM_AERISC_FABRIC_ROUTING_PATH_BASE_1D
#define ROUTING_TABLE_BASE MEM_AERISC_ROUTING_TABLE_BASE
#define EXIT_NODE_TABLE_BASE MEM_AERISC_EXIT_NODE_TABLE_BASE
#elif defined(COMPILE_FOR_IDLE_ERISC)
#define ROUTING_PATH_BASE_1D MEM_IERISC_FABRIC_ROUTING_PATH_BASE_1D
#define ROUTING_TABLE_BASE MEM_IERISC_ROUTING_TABLE_BASE
#define EXIT_NODE_TABLE_BASE MEM_IERISC_EXIT_NODE_TABLE_BASE
#elif defined(COMPILE_FOR_DISPATCH_ENGINE)
#define ROUTING_PATH_BASE_1D MEM_DISPATCH_TENSIX_ROUTING_PATH_BASE
#define ROUTING_TABLE_BASE MEM_DISPATCH_TENSIX_ROUTING_TABLE_BASE
#define EXIT_NODE_TABLE_BASE MEM_DISPATCH_TENSIX_EXIT_NODE_TABLE_BASE
#else
#define ROUTING_PATH_BASE_1D MEM_TENSIX_ROUTING_PATH_BASE_1D
#define ROUTING_TABLE_BASE MEM_TENSIX_ROUTING_TABLE_BASE
#define EXIT_NODE_TABLE_BASE MEM_TENSIX_EXIT_NODE_TABLE_BASE
#endif

#if defined(COMPILE_FOR_DISPATCH_ENGINE)
#define FABRIC_CONNECTIONS_BASE MEM_DISPATCH_TENSIX_FABRIC_CONNECTIONS_BASE
#define FABRIC_CONNECTION_LOCK_BASE MEM_DISPATCH_FABRIC_CONNECTION_LOCK_BASE
#define FABRIC_COUNTER_BASE MEM_DISPATCH_FABRIC_COUNTER_BASE
#else
#define FABRIC_CONNECTIONS_BASE MEM_TENSIX_FABRIC_CONNECTIONS_BASE
#define FABRIC_CONNECTION_LOCK_BASE MEM_FABRIC_CONNECTION_LOCK_BASE
#define FABRIC_COUNTER_BASE MEM_FABRIC_COUNTER_BASE
#endif

#include "hostdev/fabric_routing_path_interface.h"
#endif
