// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Interpretation: one value, read by typed read into its registered type, turned into what a person reads. An
// interpreter sees one element of one read and the manifest facts in its context, never bytes, another region, another
// round or another router: anything that needs two values is analysis. It never throws, whatever the value holds.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include <enchantum/enchantum.hpp>
#include <nlohmann/json.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_enum_names.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_header.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_type_registry.hpp"

namespace tt::tt_fabric::decode {

using json = nlohmann::ordered_json;

// What every value of a rank can be interpreted against: the manifest's facts, and the mesh geometry a packet's path
// is walked through. Built once per rank.
struct RankContext {
    const manifest::ManifestFacts& facts;
    const MeshGeometry& geometry;
};

// Where one value is: its rank, its router and the router's mesh, its region's path, and which element of the region
// it is. Built by the walk, so building one looks nothing up. An interpreter that needs more than its value reads it
// from here; one that needs nothing ignores it.
struct ValueContext {
    const RankContext& rank;
    // The router's mesh: its shape gives how many intra-mesh direction entries are its chips.
    const manifest::Mesh& mesh;
    // The router the value is from, for its fields, such as each ERISC's telemetry_enabled and telemetry_stats_mask.
    const manifest::Router& router;
    // Where the router is: its chip and its key there. A packet's path starts from it.
    manifest::RouterRef router_ref;
    // The region's path below the router's node, such as "fields/erisc0/code_profiling" or
    // "channels/senders/vc0/ch1/ring_buffer". The manifest's path accessors read its ERISC and its channel.
    std::string_view path;
    // Which element of the region the value is: CodeProfilingTimerResult element i is timer bit i.
    uint32_t element_index = 0;
};

// The mesh `ref`'s router is on, in `facts`. Fails when the manifest has none, which its reader would have refused.
const manifest::Mesh& get_router_mesh(const manifest::ManifestFacts& facts, const manifest::RouterRef& ref);

// -- Named functions: meaning analysis needs as well, as typed results. The interpreters call them, and so does
// analysis, which never reads JSON. Each takes its meaning from where the kernel does.

// The enumerator `value` names, in lower case, or null when it names none. EDMStatus and EriscSyncStep through their
// tables (fabric_decode_enum_names.hpp); every other enum through enchantum, which must reach its enumerators.
template <typename E>
std::optional<std::string> find_enum_name(E value) {
    if constexpr (std::is_same_v<E, EDMStatus>) {
        return find_edm_status_name(value);
    } else if constexpr (std::is_same_v<E, EriscSyncStep>) {
        return find_erisc_sync_step_name(value);
    } else {
        static_assert(
            enchantum::count<E> > 0,
            "Enchantum finds no enumerator of E: list its names in fabric_decode_enum_names.hpp, as EDMStatus's");
        const std::string_view enumerator = enchantum::to_string(value);
        if (enumerator.empty()) {
            return std::nullopt;
        }
        return visualizer::lower_name(enumerator);
    }
}

namespace detail {

// An enum value: its number, and the enumerator it names, null when it names none.
template <typename E>
json make_enum_json(E value) {
    json out;
    out["value"] = static_cast<std::underlying_type_t<E>>(value);
    const std::optional<std::string> name = find_enum_name(value);
    out["name"] = name.has_value() ? json(*name) : json(nullptr);
    return out;
}

}  // namespace detail

// Whether the peer's handshake reached this core: its local_value is MAGIC_HANDSHAKE_VALUE, which the peer writes.
bool is_handshake_complete(const erisc::datamover::handshake::handshake_info_t& info);

// Whether ERISC `erisc` of `router` writes `statistic` in the router's FabricTelemetry.
bool writes_telemetry_statistic(const manifest::Router& router, uint32_t erisc, DynamicStatistics statistic);

// How a registered type is shown. Each registered type specializes it with one of:
//
//   // One element of a region.
//   static json make_json(const T& value, const ValueContext& context);
//   // The whole region at once, for a type that means nothing one element at a time (std::byte).
//   static json make_region_json(std::span<const T> elements, const ValueContext& context);
//
// Each struct's interpreter names the members it shows, so a member added to the struct is left out until it's added
// there, and one renamed or removed fails to build.
template <typename T>
struct Interpreter;

// The bytes of a region shown as a whole: how many there are, and how many aren't zero. std::byte regions and
// inactive regions are both shown this way.
json summarize_bytes(std::span<const std::byte> bytes);

template <>
struct Interpreter<uint32_t> {
    static json make_json(uint32_t value, const ValueContext& context);
};

template <>
struct Interpreter<std::byte> {
    static json make_region_json(std::span<const std::byte> elements, const ValueContext& context);
};

template <>
struct Interpreter<EDMStatus> {
    static json make_json(EDMStatus value, const ValueContext& context);
};

template <>
struct Interpreter<TerminationSignal> {
    static json make_json(TerminationSignal value, const ValueContext& context);
};

template <>
struct Interpreter<connection_interface::ConnectionValue> {
    static json make_json(connection_interface::ConnectionValue value, const ValueContext& context);
};

template <>
struct Interpreter<CoordinatedEriscContextSwitchState> {
    static json make_json(CoordinatedEriscContextSwitchState value, const ValueContext& context);
};

template <>
struct Interpreter<erisc::datamover::handshake::handshake_info_t> {
    static json make_json(const erisc::datamover::handshake::handshake_info_t& value, const ValueContext& context);
};

template <>
struct Interpreter<SenderChannelProducerCursor> {
    static json make_json(const SenderChannelProducerCursor& value, const ValueContext& context);
};

template <>
struct Interpreter<EDMChannelWorkerLocationInfo> {
    static json make_json(const EDMChannelWorkerLocationInfo& value, const ValueContext& context);
};

template <>
struct Interpreter<ChannelTrimmingOverrides> {
    static json make_json(const ChannelTrimmingOverrides& value, const ValueContext& context);
};

template <>
struct Interpreter<CodeProfilingTimerResult> {
    static json make_json(const CodeProfilingTimerResult& value, const ValueContext& context);
};

template <>
struct Interpreter<FabricTelemetry> {
    static json make_json(const FabricTelemetry& value, const ValueContext& context);
};

// The router's own part of the routing table, its state_manager: the router's state and the host's command. The rest
// is the chip's, written once per chip by make_chip_routing_table_json (fabric_decode_routing_table.hpp).
template <>
struct Interpreter<routing_l1_info_t> {
    static json make_json(const routing_l1_info_t& value, const ValueContext& context);
};

namespace detail {

// Whether every byte of `value` is zero: a ring buffer slot no packet was ever written to, since routers zero every
// header at startup.
template <typename T>
bool is_all_zero(const T& value) {
    const auto bytes = std::bit_cast<std::array<std::byte, sizeof(T)>>(value);
    return std::ranges::all_of(bytes, [](std::byte byte) { return byte == std::byte{0}; });
}

// One ring buffer slot's header, the members every header type shares and its command. The command fields are copied
// out first: a 2D header is packed, and its members aren't bound to by reference.
template <typename Header>
json make_slot_json(const Header& header, const ValueContext& context) {
    const NocCommandFields command_fields = header.command_fields;
    json out = make_packet_header_json(header.payload_size_bytes, header.noc_send_type, header.src_ch_id);
    out["command"] = make_noc_command_json(command_fields, header.noc_send_type, context);
    return out;
}

}  // namespace detail

// Every 1D header type fabric can pick. A slot is null when it was never written, else its shared members, its
// command, its route (make_1d_route_json) and its path (make_1d_path_json).
template <uint32_t ExtensionWords>
struct Interpreter<LowLatencyPacketHeaderT<ExtensionWords>> {
    static json make_json(const LowLatencyPacketHeaderT<ExtensionWords>& value, const ValueContext& context) {
        if (detail::is_all_zero(value)) {
            return json(nullptr);
        }
        json out = detail::make_slot_json(value, context);
        std::array<uint32_t, ExtensionWords> extension_words{};
        if constexpr (ExtensionWords > 0) {
            for (uint32_t index = 0; index < ExtensionWords; ++index) {
                extension_words[index] = value.routing_fields.route_buffer[index];
            }
        }
        const auto actions = read_1d_hop_actions(value.routing_fields.value, extension_words);
        out["route"] = make_1d_route_json(actions);
        out["path"] = make_1d_path_json(actions, context);
        return out;
    }
};

// Every 2D header type fabric can pick. A slot is null when it was never written, else its shared members, its
// command, its route (make_2d_route_json) and its path (make_2d_path_json).
template <int RouteBufferSize>
struct Interpreter<HybridMeshPacketHeaderT<RouteBufferSize>> {
    static json make_json(const HybridMeshPacketHeaderT<RouteBufferSize>& value, const ValueContext& context) {
        if (detail::is_all_zero(value)) {
            return json(nullptr);
        }
        json out = detail::make_slot_json(value, context);
        std::array<uint8_t, RouteBufferSize> route_buffer{};
        for (size_t index = 0; index < route_buffer.size(); ++index) {
            route_buffer[index] = value.route_buffer[index];
        }
        // The header's mcast_params holds one hop count per planar direction, the ones before Z. make_2d_route_json's
        // array has the same length, so a change to either is caught here rather than by dropping a count.
        std::array<uint16_t, 4> mcast_params{};
        static_assert(
            std::extent_v<std::remove_reference_t<decltype(value.mcast_params)>> == mcast_params.size() &&
                mcast_params.size() == eth_chan_directions::Z,
            "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: The header's mcast_params is one hop count per "
            "eth_chan_directions direction before Z");
        for (size_t direction = 0; direction < mcast_params.size(); ++direction) {
            mcast_params[direction] = value.mcast_params[direction];
        }
        const FabricNodeId dst_start(MeshId{value.dst_start_mesh_id}, value.dst_start_chip_id);
        const Route2DMaps maps = split_2d_route_maps(route_buffer, context.mesh);
        out["route"] = make_2d_route_json(maps, dst_start, mcast_params);
        out["path"] = make_2d_path_json(maps, context);
        return out;
    }
};

// Whether T has an interpreter: a make_json for one element, or a make_region_json for the whole region.
template <typename T>
concept Interpretable = requires(const T& value, const ValueContext& context) {
    { Interpreter<T>::make_json(value, context) } -> std::same_as<json>;
} || requires(std::span<const T> elements, const ValueContext& context) {
    { Interpreter<T>::make_region_json(elements, context) } -> std::same_as<json>;
};

namespace detail {

template <typename... Ts>
consteval bool are_interpretable(manifest::TypeList<Ts...> /*types*/) {
    return (Interpretable<Ts> && ...);
}

}  // namespace detail

// Ensures that every registered type has an Interpreter.
static_assert(
    detail::are_interpretable(manifest::RegisteredTypes{}),
    "Every registered type needs an Interpreter (fabric_decode_interpret.hpp)");

}  // namespace tt::tt_fabric::decode
