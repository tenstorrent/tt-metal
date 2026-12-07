// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Interpretation: one value, read by typed read into its registered type, turned into what a person reads. An
// interpreter sees one element of one read and the manifest facts in its context, never bytes, another region, another
// round or another router: anything that needs two values is analysis. It never throws, whatever the value holds.

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <enchantum/enchantum.hpp>
#include <nlohmann/json.hpp>
#include <reflect>
#include <tt_stl/concepts.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_enum_names.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_header.hpp"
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

// Where one value is: its rank, its router's mesh, its region's path, and which element of the region it is. Built by
// the walk, so building one looks nothing up. An interpreter that needs more than its value reads it from here; one
// that needs nothing ignores it.
struct ValueContext {
    const RankContext& rank;
    // The router's mesh: its shape gives how many intra-mesh direction entries are its chips, and splits a 2D route's
    // maps.
    const manifest::Mesh& mesh;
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

// How a type is shown. The primary template walks the value (below); a type whose encoding means more than the walk
// shows specializes it with one of:
//
//   // One element of a region.
//   static json make_json(const T& value, const ValueContext& context);
//   // The whole region at once, for a type that means nothing one element at a time (std::byte).
//   static json make_region_json(std::span<const T> elements, const ValueContext& context);
template <typename T>
struct Interpreter;

// Whether T has an interpreter: a make_json for one element, or a make_region_json for the whole region.
template <typename T>
concept Interpretable = requires(const T& value, const ValueContext& context) {
    { Interpreter<T>::make_json(value, context) } -> std::same_as<json>;
} || requires(std::span<const T> elements, const ValueContext& context) {
    { Interpreter<T>::make_region_json(elements, context) } -> std::same_as<json>;
};

namespace detail {

// The type of an array's elements.
template <typename T>
using array_element_t = std::remove_cvref_t<decltype(*std::begin(std::declval<const T&>()))>;

// A struct as an object of every member by its name, padding included, each through its own type's interpreter: the
// walk's rule for a struct, which a specialization calls when it changes only some members.
template <visualizer::is_reflectable_struct T>
json make_struct_members_json(const T& value, const ValueContext& context) {
    return visualizer::make_struct_members_json(value, [&](const auto& member) {
        return Interpreter<std::remove_cvref_t<decltype(member)>>::make_json(member, context);
    });
}

// Whether every member of the struct T has an interpreter.
template <visualizer::is_reflectable_struct T>
consteval bool are_members_interpretable() {
    return []<size_t... Index>(std::index_sequence<Index...>) {
        return (Interpretable<visualizer::member_type_t<Index, T>> && ...);
    }(std::make_index_sequence<reflect::size<T>()>{});
}

}  // namespace detail

// Whether the primary interpreter's walk can show T: an enum, an integer, an array of a type with an interpreter, or a
// struct reflection can read whose members all have one. A union, a struct with bitfields or constructors, and a
// float aren't: they need their own specialization.
//
// A struct with a C array member passes this check but can't be walked: reflection counts each of the array's elements
// as a member, and the build fails inside the reflect library. Such a struct needs its own specialization too.
template <typename T>
concept Walkable = std::is_enum_v<T> || std::is_integral_v<T> ||
                   (visualizer::is_array<T> && Interpretable<detail::array_element_t<T>>) ||
                   (visualizer::is_reflectable_struct<T> && detail::are_members_interpretable<T>());

// The walk, for any type without a specialization: what the type's definition says, with no meaning added.
//
//   enum      { value, name }, name null when no enumerator has the value
//   integer   the number
//   array     a list, each element through its own type's interpreter
//   struct    an object of every member by its name, padding included, each through its own type's interpreter
//
// Each element and member goes back through Interpreter, so a specialization applies wherever its type appears. A
// member added to a kernel struct appears in the decoded file, and a renamed one changes its key.
template <typename T>
struct Interpreter {
    static json make_json(const T& value, const ValueContext& context)
        requires Walkable<T>
    {
        if constexpr (std::is_enum_v<T>) {
            return detail::make_enum_json(value);
        } else if constexpr (std::is_integral_v<T>) {
            return json(value);
        } else if constexpr (visualizer::is_array<T>) {
            return visualizer::make_range_elements_json(value, [&](const auto& element) {
                return Interpreter<detail::array_element_t<T>>::make_json(element, context);
            });
        } else if constexpr (visualizer::is_reflectable_struct<T>) {
            return detail::make_struct_members_json(value, context);
        } else {
            static_assert(ttsl::concepts::always_false_v<T>, "Walkable lets through a type the walk has no rule for");
        }
    }
};

// The bytes of a region shown as a whole: how many there are, and how many aren't zero. std::byte regions and
// inactive regions are both shown this way.
json summarize_bytes(std::span<const std::byte> bytes);

template <>
struct Interpreter<std::byte> {
    static json make_region_json(std::span<const std::byte> elements, const ValueContext& context);
};

// A worker's NOC coordinates. The walk can't read WorkerXY's members: it has constructors, so it isn't an aggregate.
template <>
struct Interpreter<WorkerXY> {
    static json make_json(const WorkerXY& value, const ValueContext& context);
};

// The walk, after the timer's name: element i of the region is timer bit i.
template <>
struct Interpreter<CodeProfilingTimerResult> {
    static json make_json(const CodeProfilingTimerResult& value, const ValueContext& context);
};

// A 64-bit timestamp or counter the kernel keeps as one word or two halves: the whole word. The walk can't read a
// union.
template <>
struct Interpreter<RiscTimestampV2> {
    static json make_json(const RiscTimestampV2& value, const ValueContext& context);
};

// A mask of statistics, such as StaticInfo's supported_stats: its number, the names of the one-bit statistics set in
// it, and, only when some are set, the bits no statistic names. The walk would show it as one enumerator.
template <>
struct Interpreter<DynamicStatistics> {
    static json make_json(DynamicStatistics value, const ValueContext& context);
};

// Every member by its name, padding included, listed by hand: the walk can't read its padding and scratch C arrays.
template <>
struct Interpreter<erisc::datamover::handshake::handshake_info_t> {
    static json make_json(const erisc::datamover::handshake::handshake_info_t& value, const ValueContext& context);
};

// Every member by its name, listed by hand: the walk can't read its erisc C array.
template <>
struct Interpreter<DynamicInfo> {
    static json make_json(const DynamicInfo& value, const ValueContext& context);
};

// Every member by its name, listed by hand since the walk can't read its scratch C array, with postcode as an
// EDMStatus, for this build's layout. A block of another version is another layout, so it's shown as its version and
// raw words.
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

// Every 1D header type fabric can pick: its shared members, its command and its route (make_1d_route_json). Where the
// route takes the packet, and whether the slot was ever written, are the ring buffer's analysis
// (fabric_decode_packet_path.hpp).
template <uint32_t ExtensionWords>
struct Interpreter<LowLatencyPacketHeaderT<ExtensionWords>> {
    static json make_json(const LowLatencyPacketHeaderT<ExtensionWords>& value, const ValueContext& context) {
        json out = detail::make_slot_json(value, context);
        out["route"] = make_1d_route_json(read_1d_header_hop_actions(value));
        return out;
    }
};

// Every 2D header type fabric can pick: its shared members, its command and its route (make_2d_route_json). The path
// and whether the slot was written are the ring buffer's analysis, as in 1D.
template <int RouteBufferSize>
struct Interpreter<HybridMeshPacketHeaderT<RouteBufferSize>> {
    static json make_json(const HybridMeshPacketHeaderT<RouteBufferSize>& value, const ValueContext& context) {
        json out = detail::make_slot_json(value, context);
        const std::array<uint8_t, RouteBufferSize> route_buffer = copy_2d_route_buffer(value);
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
        return out;
    }
};

namespace detail {

template <typename... Ts>
consteval bool are_interpretable(manifest::TypeList<Ts...> /*types*/) {
    return (Interpretable<Ts> && ...);
}

}  // namespace detail

// Ensures that every registered type has an Interpreter: the walk, or its own specialization where the walk can't
// show it, such as a union.
static_assert(
    detail::are_interpretable(manifest::RegisteredTypes{}),
    "Every registered type needs an Interpreter: the walk can't show one, so give it a specialization "
    "(fabric_decode_interpret.hpp)");

}  // namespace tt::tt_fabric::decode
