// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Interpretation: one value, read by typed read into its registered type, turned into what a person reads. A value is
// shown as the serializer writes it, kernel structs included; a meaning that needs more than the struct says is a
// Serializer's wire type, or, where it needs the value's context, an Interpreter's Output. An interpreter sees one
// element of one read and the manifest facts in its context, never bytes, another region, another round or another
// router: anything that needs two values is analysis. It never throws, whatever the value holds.

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <nlohmann/json.hpp>
#include <reflect>
#include <tt_stl/concepts.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_enum_names.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_header.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"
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

// -- How a value is shown.
//
// A value is written by the serializer (fabric_visualizer_serialize.hpp), as any visualizer type is: a kernel struct
// as its members by name, padding included, an enum by its name, an array as a list. A kernel type whose meaning is
// more than its members has a Serializer here, a wire type that holds the meaning (below), so it's shown by it wherever
// it appears, inside another kernel struct too.
//
// Only a meaning that needs where the value is, its ValueContext, has an Interpreter: a specialization with an Output,
// which the serializer writes, and one of
//
//   // One element of a region.
//   static Output interpret(const T& value, const ValueContext& context);
//   // The whole region at once, for a type that means nothing one element at a time (std::byte).
//   static Output interpret_region(std::span<const T> elements, const ValueContext& context);
template <typename T>
struct Interpreter;

// A specialization that interprets one element into its Output.
template <typename T>
concept has_element_interpreter = requires(const T& value, const ValueContext& context) {
    typename Interpreter<T>::Output;
    { Interpreter<T>::interpret(value, context) } -> std::same_as<typename Interpreter<T>::Output>;
};

// A specialization that interprets a whole region into its Output.
template <typename T>
concept has_region_interpreter = requires(std::span<const T> elements, const ValueContext& context) {
    typename Interpreter<T>::Output;
    { Interpreter<T>::interpret_region(elements, context) } -> std::same_as<typename Interpreter<T>::Output>;
};

// Whether decode can show a T: by its Interpreter, or as the serializer writes it.
template <typename T>
concept Interpretable = has_element_interpreter<T> || has_region_interpreter<T> || visualizer::has_serialize_rule<T>;

namespace detail {

template <typename T>
struct Shown {
    using type = T;
};

template <has_element_interpreter T>
struct Shown<T> {
    using type = typename Interpreter<T>::Output;
};

}  // namespace detail

// What one element of a T is shown as: its Interpreter's Output, or the T itself.
template <typename T>
using shown_t = typename detail::Shown<T>::type;

// One element of a T, as it's shown.
template <typename T>
shown_t<T> make_shown(const T& value, const ValueContext& context) {
    if constexpr (has_element_interpreter<T>) {
        return Interpreter<T>::interpret(value, context);
    } else {
        return value;
    }
}

// One element's JSON, as it's shown. A type shown only as a whole region has none.
template <typename T>
json make_interpreted_json(const T& value, const ValueContext& context) {
    return visualizer::write_json(make_shown(value, context));
}

// -- Meanings that need no context: the wire types of the kernel types' Serializers, below.

// A worker's NOC coordinates. WorkerXY has constructors, so it isn't an aggregate reflect can read.
struct WorkerCoordinates {
    uint16_t x = 0;
    uint16_t y = 0;
};
static_assert(
    sizeof(WorkerXY) == sizeof(WorkerCoordinates),
    "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: WorkerCoordinates mirrors WorkerXY");

// A mask of a flag enum's enumerators: its number, the names of the one-bit enumerators set in it, and the bits no
// enumerator names, null when there are none. Its own enum would be written as one enumerator.
template <typename E>
struct FlagsView {
    std::underlying_type_t<E> value = 0;
    std::vector<std::string> names;
    std::optional<std::underlying_type_t<E>> unnamed_bits;
};

// handshake_info_t's members, by name, padding included: reflect can't read its padding and scratch C arrays.
struct HandshakeInfoView {
    uint32_t local_value = 0;
    uint16_t neighbor_mesh_id = 0;
    uint8_t neighbor_device_id = 0;
    uint8_t padding0 = 0;
    std::array<uint32_t, 2> padding{};
    std::array<uint32_t, 4> scratch{};
};
static_assert(
    sizeof(erisc::datamover::handshake::handshake_info_t) == sizeof(HandshakeInfoView) &&
        std::extent_v<decltype(erisc::datamover::handshake::handshake_info_t::padding)> ==
            std::tuple_size_v<decltype(HandshakeInfoView::padding)> &&
        std::extent_v<decltype(erisc::datamover::handshake::handshake_info_t::scratch)> ==
            std::tuple_size_v<decltype(HandshakeInfoView::scratch)>,
    "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: HandshakeInfoView mirrors handshake_info_t");

// DynamicInfo's members, by name: reflect can't read its erisc C array.
struct DynamicInfoView {
    BandwidthTelemetry tx_bandwidth{};
    BandwidthTelemetry rx_bandwidth{};
    std::array<EriscDynamicEntry, 2> erisc{};
};
static_assert(
    sizeof(DynamicInfo) == sizeof(DynamicInfoView) &&
        std::extent_v<decltype(DynamicInfo::erisc)> == std::tuple_size_v<decltype(DynamicInfoView::erisc)>,
    "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: DynamicInfoView mirrors DynamicInfo");

// The router's own part of the routing table, its state_manager: the router's state and the host's command. The rest
// is the chip's, decoded once per chip by decode_chip_routing_table (fabric_decode_routing_table.hpp).
struct RouterStateView {
    RouterState state{};
    RouterCommand command{};
};
static_assert(
    sizeof(RouterStateManager) == sizeof(RouterState) + sizeof(RouterStateManager::padding0) + sizeof(RouterCommand) +
                                      sizeof(RouterStateManager::padding1) &&
        offsetof(RouterStateManager, state) == 0 && offsetof(RouterStateManager, command) == 16,
    "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: RouterStateView mirrors RouterStateManager's non-padding members");

}  // namespace tt::tt_fabric::decode

namespace tt::tt_fabric::visualizer {

// Write-only: decode writes these, and nothing reads them back. Each is for a type only decode writes. The manifest
// keeps a device type only inside an L1At or StreamReg, which never writes a value.

template <>
struct Serializer<WorkerXY> {
    using Wire = decode::WorkerCoordinates;
    static Wire to_wire(const WorkerXY& value);
};

// A 64-bit timestamp or counter the kernel keeps as one word or two halves: the whole word. Reflect can't read a union.
template <>
struct Serializer<RiscTimestampV2> {
    using Wire = uint64_t;
    static Wire to_wire(const RiscTimestampV2& value);
};

// A mask of statistics, such as StaticInfo's supported_stats.
template <>
struct Serializer<DynamicStatistics> {
    using Wire = decode::FlagsView<DynamicStatistics>;
    static Wire to_wire(DynamicStatistics value);
};

template <>
struct Serializer<erisc::datamover::handshake::handshake_info_t> {
    using Wire = decode::HandshakeInfoView;
    static Wire to_wire(const erisc::datamover::handshake::handshake_info_t& value);
};

template <>
struct Serializer<DynamicInfo> {
    using Wire = decode::DynamicInfoView;
    static Wire to_wire(const DynamicInfo& value);
};

// Only what is the router core's own, its state_manager.
template <>
struct Serializer<routing_l1_info_t> {
    using Wire = decode::RouterStateView;
    static Wire to_wire(const routing_l1_info_t& value);
};

// The enums enchantum can't reach, by their tables' names (fabric_decode_enum_names.hpp), or a value no enumerator
// names as its number.
template <>
struct Serializer<EDMStatus> {
    using Wire = std::string;
    static Wire to_wire(EDMStatus value);
};

template <>
struct Serializer<EriscSyncStep> {
    using Wire = std::string;
    static Wire to_wire(EriscSyncStep value);
};

}  // namespace tt::tt_fabric::visualizer

namespace tt::tt_fabric::decode {

// -- Meanings that need the context: the Interpreters.

// The bytes of a region shown as a whole: how many there are, and how many aren't zero. std::byte regions and
// inactive regions are both shown this way.
struct ByteCounts {
    uint64_t size_bytes = 0;
    uint64_t nonzero_bytes = 0;
};

ByteCounts count_bytes(std::span<const std::byte> bytes);

template <>
struct Interpreter<std::byte> {
    using Output = ByteCounts;
    static Output interpret_region(std::span<const std::byte> elements, const ValueContext& context);
};

// A code profiling timer's result: the timer it is, then its members. Element i of the region is timer bit i; null past
// the timers a word has.
struct CodeProfilingTimerView {
    std::optional<CodeProfilingTimerType> timer;
    uint64_t total_cycles = 0;
    uint64_t num_instances = 0;
};
static_assert(
    reflect::size<CodeProfilingTimerResult>() == 2,
    "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: CodeProfilingTimerView lists CodeProfilingTimerResult's members");

template <>
struct Interpreter<CodeProfilingTimerResult> {
    using Output = CodeProfilingTimerView;
    static Output interpret(const CodeProfilingTimerResult& value, const ValueContext& context);
};

// A FabricTelemetry of this build's layout: every member by its name, listed since reflect can't read its scratch C
// array, with postcode as the kernel's EDMStatus.
struct FabricTelemetryView {
    StaticInfo static_info{};
    DynamicInfo dynamic_info{};
    EDMStatus postcode{};
    std::array<uint32_t, 7> scratch{};
};
static_assert(
    sizeof(FabricTelemetry) == sizeof(FabricTelemetryView) &&
        std::extent_v<decltype(FabricTelemetry::scratch)> == std::tuple_size_v<decltype(FabricTelemetryView::scratch)>,
    "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: FabricTelemetryView mirrors FabricTelemetry");

// A FabricTelemetry of another version, which is another layout: its version, and its words as they are.
struct OtherFabricTelemetryVersion {
    uint32_t version = 0;
    std::vector<uint32_t> raw;
};

// This build's layout, or, for a block of another version, its version and raw words. Which version is this build's
// is the context's.
template <>
struct Interpreter<FabricTelemetry> {
    using Output = std::variant<FabricTelemetryView, OtherFabricTelemetryVersion>;
    static Output interpret(const FabricTelemetry& value, const ValueContext& context);
};

// One ring buffer slot's header: the members every header type shares, from PacketHeaderBase, then its command and its
// route.
struct PacketHeaderView {
    NocSendType noc_send_type{};
    uint16_t payload_size_bytes = 0;
    uint8_t src_ch_id = 0;
    std::optional<NocCommand> command;
    PacketRoute route;
};

namespace detail {

// A slot's header shared members and command. The members are copied out first: a 2D header is packed, and its
// members aren't bound to by reference.
template <typename Header>
PacketHeaderView make_slot_view(const Header& header, const ValueContext& context) {
    const NocCommandFields command_fields = header.command_fields;
    const NocSendType noc_send_type = header.noc_send_type;
    return PacketHeaderView{
        .noc_send_type = noc_send_type,
        .payload_size_bytes = header.payload_size_bytes,
        .src_ch_id = header.src_ch_id,
        .command = decode_noc_command(command_fields, noc_send_type, context)};
}

}  // namespace detail

// Every 1D header type fabric can pick: its shared members, its command and its route (decode_1d_route). Where the
// route takes the packet, and whether the slot was ever written, are the ring buffer's analysis
// (fabric_decode_packet_path.hpp).
template <uint32_t ExtensionWords>
struct Interpreter<LowLatencyPacketHeaderT<ExtensionWords>> {
    using Output = PacketHeaderView;
    static Output interpret(const LowLatencyPacketHeaderT<ExtensionWords>& value, const ValueContext& context) {
        PacketHeaderView out = detail::make_slot_view(value, context);
        out.route = decode_1d_route(read_1d_header_hop_actions(value));
        return out;
    }
};

// Every 2D header type fabric can pick: its shared members, its command and its route (decode_2d_route). The path and
// whether the slot was written are the ring buffer's analysis, as in 1D.
template <int RouteBufferSize>
struct Interpreter<HybridMeshPacketHeaderT<RouteBufferSize>> {
    using Output = PacketHeaderView;
    static Output interpret(const HybridMeshPacketHeaderT<RouteBufferSize>& value, const ValueContext& context) {
        PacketHeaderView out = detail::make_slot_view(value, context);
        const std::array<uint8_t, RouteBufferSize> route_buffer = copy_2d_route_buffer(value);
        // The header's mcast_params holds one hop count per planar direction, the ones before Z. decode_2d_route's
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
        out.route = decode_2d_route(maps, dst_start, mcast_params);
        return out;
    }
};

namespace detail {

template <typename... Ts>
consteval bool are_interpretable(manifest::TypeList<Ts...> /*types*/) {
    return (Interpretable<Ts> && ...);
}

// What alternative(s) a registered type T contributes to DecodedElement:
// - region-level interpreter (std::byte): none (shown directly as ByteCounts in ReadValue)
// - element-level interpreter returning std::variant<As...>: flattened As...
// - element-level interpreter returning Output: Output
// - Serializer whose Wire is a reflectable struct: Wire (so every struct alternative carries a "kind" discriminant)
// - everything else: T
template <typename T>
struct ElementAlternatives {
    using type = manifest::TypeList<T>;
};

template <has_region_interpreter T>
struct ElementAlternatives<T> {
    using type = manifest::TypeList<>;
};

template <has_element_interpreter T>
struct ElementAlternatives<T> {
    using type = manifest::TypeList<typename Interpreter<T>::Output>;
};

template <has_element_interpreter T>
    requires ttsl::is_specialization_v<typename Interpreter<T>::Output, std::variant>
struct ElementAlternatives<T> {
    template <typename V>
    struct Unpack;
    template <typename... As>
    struct Unpack<std::variant<As...>> {
        using type = manifest::TypeList<As...>;
    };
    using type = typename Unpack<typename Interpreter<T>::Output>::type;
};

template <typename T>
    requires(
        !has_region_interpreter<T> && !has_element_interpreter<T> && visualizer::detail::has_wire<T> &&
        visualizer::is_reflectable_struct<typename visualizer::Serializer<T>::Wire>)
struct ElementAlternatives<T> {
    using type = manifest::TypeList<typename visualizer::Serializer<T>::Wire>;
};

template <typename Acc, typename List>
struct UniqueTypeList;

template <typename... Acc>
struct UniqueTypeList<manifest::TypeList<Acc...>, manifest::TypeList<>> {
    using type = manifest::TypeList<Acc...>;
};

template <typename... Acc, typename Head, typename... Tail>
struct UniqueTypeList<manifest::TypeList<Acc...>, manifest::TypeList<Head, Tail...>>
    : UniqueTypeList<
          std::conditional_t<
              (std::is_same_v<Head, Acc> || ...),
              manifest::TypeList<Acc...>,
              manifest::TypeList<Acc..., Head>>,
          manifest::TypeList<Tail...>> {};

template <typename List>
struct CollectElementAlternatives;

template <typename... Ts>
struct CollectElementAlternatives<manifest::TypeList<Ts...>> {
    using concatenated = typename manifest::detail::concat_type_lists<typename ElementAlternatives<Ts>::type...>::type;
    using unique = typename UniqueTypeList<manifest::TypeList<>, concatenated>::type;
};

template <typename List>
struct TypeListToVariant;

template <typename... Ts>
struct TypeListToVariant<manifest::TypeList<Ts...>> {
    using type = std::variant<Ts...>;
};

}  // namespace detail

// Ensures that every registered type can be shown: by the serializer, or by an Interpreter where its meaning needs the
// value's context. A union, a struct with bitfields and a float have no rule: give one a Serializer here.
static_assert(
    detail::are_interpretable(manifest::RegisteredTypes{}),
    "Every registered type needs a serializer rule or an Interpreter: give it a Serializer or an Interpreter "
    "(fabric_decode_interpret.hpp)");

// Sum type of every element value any registered region type can produce, derived automatically from RegisteredTypes.
using DecodedElement = typename detail::TypeListToVariant<
    typename detail::CollectElementAlternatives<manifest::RegisteredTypes>::unique>::type;

// Turns one interpreted element of registered type T into a DecodedElement.
template <typename T>
DecodedElement make_decoded_element(const T& value, const ValueContext& context) {
    if constexpr (has_element_interpreter<T>) {
        auto shown = Interpreter<T>::interpret(value, context);
        if constexpr (ttsl::is_specialization_v<std::remove_cvref_t<decltype(shown)>, std::variant>) {
            return std::visit(
                [](auto&& alternative) -> DecodedElement {
                    return DecodedElement(std::forward<decltype(alternative)>(alternative));
                },
                std::move(shown));
        } else {
            return DecodedElement(std::move(shown));
        }
    } else if constexpr (visualizer::detail::has_wire<T>) {
        if constexpr (visualizer::is_reflectable_struct<typename visualizer::Serializer<T>::Wire>) {
            return DecodedElement(visualizer::Serializer<T>::to_wire(value));
        } else {
            return DecodedElement(value);
        }
    } else {
        return DecodedElement(value);
    }
}

}  // namespace tt::tt_fabric::decode
