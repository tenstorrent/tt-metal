// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fmt/base.h>
#include <stdint.h>
#include <array>
#include <cstddef>
#include <functional>
#include <ostream>
#include <optional>
#include <utility>
#include <vector>
#include <tt_stl/strong_type.hpp>

namespace tt::tt_fabric {

enum class FabricConfig : uint32_t {
    DISABLED = 0,
    FABRIC_1D_NEIGHBOR_EXCHANGE = 1,  // 1D topology with no forwarding between non-adjacent devices
    FABRIC_1D = 2,                    // 1D routing and no deadlock avoidance
    FABRIC_1D_RING = 3,               // 1D routing and deadlock avoidance using datelines
    FABRIC_2D = 4,                    // 2D routing
    FABRIC_2D_TORUS_X = 5,            // 2D routing and deadlock avoidance along X axis
    FABRIC_2D_TORUS_Y = 6,            // 2D routing and deadlock avoidance along Y axis
    FABRIC_2D_TORUS_XY = 7,           // 2D routing and deadlock avoidance along XY axes
    CUSTOM = 8,
    MGD_DEFAULT = 9  // The local mesh's default from its mesh graph descriptor dim_types; resolved when set
};

// tensix extension for fabric routers, used to build connections between worker - fabric router, upstream fabric router
// - downstream fabric router.
enum class FabricTensixConfig : uint32_t {
    DISABLED = 0,  // not using tensix extension
    MUX = 1,       // using mux kernel as tensix extension
    UDM = 2,       // in udm (unified datamovement) mode, we build both mux and relay kernels as tensix extension
};

// Unified Datamovement knob for configuring fabric with different parameters
enum class FabricUDMMode : uint32_t {
    DISABLED = 0,
    ENABLED = 1,
};

// Fabric manager mode configuration
enum class FabricManagerMode : uint32_t {
    INIT_FABRIC = 1 << 0,
    TERMINATE_FABRIC = 1 << 1,
    ENABLED = (INIT_FABRIC & TERMINATE_FABRIC),
    DEFAULT =
        (INIT_FABRIC |
         TERMINATE_FABRIC),  // Maintains behaviour of Metal runtime, which fully initializes and terminates fabric
};
FabricManagerMode operator|(FabricManagerMode lhs, FabricManagerMode rhs);
FabricManagerMode operator&(FabricManagerMode lhs, FabricManagerMode rhs);
bool has_flag(FabricManagerMode flags, FabricManagerMode test_flag);

inline constexpr std::size_t MAX_NUM_FABRIC_VCS = 3;

// PackedChannels geometry constants (Blackhole 2D VC0):
// Q = 128 B quantum (LOG2_Q = 7), N_q <= 2,047 (fits 1-instruction RV32I `andi 0x7FF`),
// contiguous tail overhang G = q_max - 1 quanta.
inline constexpr std::size_t PACKED_CHANNEL_QUANTUM_BYTES = 128;
inline constexpr std::size_t PACKED_CHANNEL_LOG2_QUANTUM = 7;
inline constexpr std::size_t PACKED_CHANNEL_MAX_LOGICAL_QUANTA = 2047;
inline constexpr uint16_t PACKED_CHANNEL_STREAM_ID_FLAG = 0x8000u;

constexpr std::size_t packed_channel_q_max(std::size_t channel_buffer_size_bytes) {
    return (channel_buffer_size_bytes + PACKED_CHANNEL_QUANTUM_BYTES - 1) / PACKED_CHANNEL_QUANTUM_BYTES;
}

constexpr std::size_t packed_channel_overhang_quanta(std::size_t channel_buffer_size_bytes) {
    return packed_channel_q_max(channel_buffer_size_bytes) - 1;
}

constexpr std::size_t packed_channel_physical_bytes(
    std::size_t logical_quanta, std::size_t channel_buffer_size_bytes) {
    return (logical_quanta + packed_channel_overhang_quanta(channel_buffer_size_bytes)) * PACKED_CHANNEL_QUANTUM_BYTES;
}

// Per-VC router channel buffer allocation mode.
// FIXED_SLOT: uniform fixed-size slots sized to the worst-case packet (stock behavior, zero overhead).
// PACKED: quantum-packed circular buffer with contiguous tail overhang (Blackhole 2D VC0).
enum class ChannelBufferMode : uint8_t {
    FIXED_SLOT = 0,
    PACKED = 1,
};

// Configuration for router-level parameters
// Extensible for future router tuning (buffer counts, VC settings, etc.)
struct FabricRouterConfig {
    // Optional override for maximum packet payload size (bytes)
    // If not set, uses architecture and routing mode defaults
    std::optional<size_t> max_packet_payload_size_bytes = std::nullopt;
    // Per-VC channel buffer allocation mode (defaults to FIXED_SLOT on all VCs)
    std::array<ChannelBufferMode, MAX_NUM_FABRIC_VCS> channel_buffer_mode_by_vc = {
        ChannelBufferMode::FIXED_SLOT,
        ChannelBufferMode::FIXED_SLOT,
        ChannelBufferMode::FIXED_SLOT,
    };
};

enum class FabricType {
    MESH = 1 << 0,
    TORUS_X = 1 << 1,  // Connections along mesh_coord[1]
    TORUS_Y = 1 << 2,  // Connections along mesh_coord[0]
    TORUS_XY = (TORUS_X | TORUS_Y),
};

FabricType operator|(FabricType lhs, FabricType rhs);
FabricType operator&(FabricType lhs, FabricType rhs);
bool has_flag(FabricType flags, FabricType test_flag);

// A declared torus dimension realizes a distinct wrap edge only at size three or
// larger. Size-one and size-two dimensions retain ordinary mesh links.
constexpr bool is_genuine_torus_dim(uint32_t dim_size) { return dim_size > 2; }

constexpr bool is_genuine_torus_axis(int32_t dim_size) {
    return dim_size > 0 && is_genuine_torus_dim(static_cast<uint32_t>(dim_size));
}

// MESH=0, first-dim wrap=1, second-dim wrap=2, both=3. First/second follow the
// row-major dim order used by PGD flatten variants (TORUSX wraps dims[0]).
constexpr int torus_variant_priority(bool wrap_first_dim, bool wrap_second_dim) {
    if (wrap_first_dim && wrap_second_dim) {
        return 3;
    }
    if (wrap_second_dim) {
        return 2;
    }
    if (wrap_first_dim) {
        return 1;
    }
    return 0;
}

inline std::vector<int32_t> row_major_coords_from_linear_index(
    uint32_t linear_index, const std::vector<int32_t>& dims) {
    std::vector<int32_t> coords(dims.size());
    int32_t remaining = static_cast<int32_t>(linear_index);
    for (int32_t dim_idx = static_cast<int32_t>(dims.size()) - 1; dim_idx >= 0; --dim_idx) {
        const int32_t dim_size = dims[static_cast<size_t>(dim_idx)];
        coords[static_cast<size_t>(dim_idx)] = remaining % dim_size;
        remaining /= dim_size;
    }
    return coords;
}

inline uint32_t row_major_linear_index_from_coords(
    const std::vector<int32_t>& coords, const std::vector<int32_t>& dims) {
    uint32_t linear_index = 0;
    uint32_t multiplier = 1;
    for (int32_t dim_idx = static_cast<int32_t>(dims.size()) - 1; dim_idx >= 0; --dim_idx) {
        linear_index += static_cast<uint32_t>(coords[static_cast<size_t>(dim_idx)]) * multiplier;
        multiplier *= static_cast<uint32_t>(dims[static_cast<size_t>(dim_idx)]);
    }
    return linear_index;
}

// MeshShape axis 0 (north/south) maps to TORUS_Y; axis 1 (east/west) maps to TORUS_X.
constexpr FabricType torus_flag_for_axis(uint32_t axis) {
    return axis == 0 ? FabricType::TORUS_Y : FabricType::TORUS_X;
}

enum class FabricReliabilityMode : uint32_t {

    // When fabric is initialized, user expects live links/devices to exactly match the mesh graph descriptor.
    // Any downed devices/links will result in some sort of error condition being reported.
    STRICT_SYSTEM_HEALTH_SETUP_MODE = 0,

    // When fabric is initialized, user is flexible towards downed links/devices. This mode specifies that fabric
    // can be initialized with fewer routing planes than are in the mesh graph descriptor, according to the number
    // of live links in the system
    RELAXED_SYSTEM_HEALTH_SETUP_MODE = 1,

    // Unsupported - fabric can be setup at runtime. Placeholder
    DYNAMIC_RECONFIGURATION_SETUP_MODE = 2,
};

}  // namespace tt::tt_fabric

namespace tt::tt_fabric {

using MeshId = ttsl::StrongType<uint32_t, struct MeshIdTag>;
using MeshHostRankId = ttsl::StrongType<uint32_t, struct HostRankTag>;
using SwitchId = ttsl::StrongType<uint32_t, struct SwitchIdTag>;

// Sentinel value indicating that TT_MESH_HOST_RANK environment variable is unset
constexpr MeshHostRankId MESH_HOST_RANK_UNSET{UINT32_MAX};

// Mesh-local logical chip id (row-major node within a single mesh), matching FabricNodeId::chip_id. The full
// FabricNodeId (mesh_id + chip_id) is only known once a logical MeshId is assigned, so pre-assignment contexts
// carry just the chip id.
using LogicalChipId = uint32_t;

// Node id within one PGD grouping's adjacency graph (proto Instance.id). Named so it is not
// conflated with LogicalChipId (a mesh-local MGD chip) or a physical chip id.
using GroupingChipId = uint32_t;

// Stable numeric handle of one resolved PGD grouping instance (groupings are otherwise identified
// by their name/type strings).
using PhysicalGroupingId = uint32_t;

/**
 * @brief Represents a fabric node identifier combining mesh ID and logical chip ID
 */
class FabricNodeId {
public:
    explicit FabricNodeId(MeshId mesh_id_val, LogicalChipId chip_id_val);
    MeshId mesh_id{0};
    LogicalChipId chip_id = 0;
};

bool operator==(const FabricNodeId& lhs, const FabricNodeId& rhs);
bool operator!=(const FabricNodeId& lhs, const FabricNodeId& rhs);
bool operator<(const FabricNodeId& lhs, const FabricNodeId& rhs);
bool operator>(const FabricNodeId& lhs, const FabricNodeId& rhs);
bool operator<=(const FabricNodeId& lhs, const FabricNodeId& rhs);
bool operator>=(const FabricNodeId& lhs, const FabricNodeId& rhs);
std::ostream& operator<<(std::ostream& os, const MeshId& mesh_id);
std::ostream& operator<<(std::ostream& os, const FabricNodeId& fabric_node_id);

}  // namespace tt::tt_fabric

namespace std {
template <>
struct hash<tt::tt_fabric::FabricNodeId> {
    size_t operator()(const tt::tt_fabric::FabricNodeId& fabric_node_id) const noexcept;
};
}  // namespace std

template <>
struct fmt::formatter<tt::tt_fabric::FabricNodeId> {
    constexpr auto parse(format_parse_context& ctx) -> format_parse_context::iterator { return ctx.end(); }

    auto format(const tt::tt_fabric::FabricNodeId& node_id, format_context& ctx) const -> format_context::iterator;
};

template <>
struct fmt::formatter<tt::tt_fabric::MeshId> {
    constexpr auto parse(format_parse_context& ctx) -> format_parse_context::iterator { return ctx.end(); }

    auto format(const tt::tt_fabric::MeshId& mesh_id, format_context& ctx) const -> format_context::iterator;
};

namespace tt::tt_metal {

// Physical port / cable type for ethernet connections
enum class PortType {
    UNKNOWN,
    TRACE,
    QSFP_DD,
    WARP100,
    WARP400,
    LINKING_BOARD_1,
    LINKING_BOARD_2,
    LINKING_BOARD_3,
};

using AsicID = ttsl::StrongType<uint64_t, struct AsicIDTag>;
using TrayID = ttsl::StrongType<uint32_t, struct TrayIDTag>;
using ASICLocation = ttsl::StrongType<uint32_t, struct ASICLocationTag>;
using ASICPosition = std::pair<TrayID, ASICLocation>;
using RackID = ttsl::StrongType<uint32_t, struct RackIDTag>;
using UID = ttsl::StrongType<uint32_t, struct UIDTag>;
using HallID = ttsl::StrongType<uint32_t, struct HallIDTag>;
using AisleID = ttsl::StrongType<uint32_t, struct AisleIDTag>;

// Stream operators for StrongType types
std::ostream& operator<<(std::ostream& os, const AsicID& asic_id);
std::ostream& operator<<(std::ostream& os, const TrayID& tray_id);
std::ostream& operator<<(std::ostream& os, const ASICLocation& asic_location);

// Describes the fabric topology and routing configuration for the devices in the environment.
// These parameters determine how devices are interconnected and how data is routed between them.
struct FabricSettings {
    tt_fabric::FabricConfig fabric_config = tt_fabric::FabricConfig::DISABLED;
    tt_fabric::FabricReliabilityMode reliability_mode =
        tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE;
    std::optional<uint8_t> num_routing_planes = std::nullopt;
    tt_fabric::FabricTensixConfig fabric_tensix_config = tt_fabric::FabricTensixConfig::DISABLED;
    tt_fabric::FabricUDMMode fabric_udm_mode = tt_fabric::FabricUDMMode::DISABLED;
    tt_fabric::FabricManagerMode fabric_manager = tt_fabric::FabricManagerMode::DEFAULT;
    tt_fabric::FabricRouterConfig router_config = {};
    // This process's binding into the mesh graph descriptor. Defaults to mesh 0 with the host rank left to the
    // topology mapper; TT_MESH_ID / TT_MESH_HOST_RANK, when set, override these.
    tt_fabric::MeshId mesh_id = tt_fabric::MeshId{0};
    tt_fabric::MeshHostRankId host_rank = tt_fabric::MESH_HOST_RANK_UNSET;
};

}  // namespace tt::tt_metal

template <>
struct fmt::formatter<tt::tt_metal::AsicID> {
    constexpr auto parse(format_parse_context& ctx) -> format_parse_context::iterator { return ctx.end(); }

    auto format(const tt::tt_metal::AsicID& asic_id, format_context& ctx) const -> format_context::iterator;
};
