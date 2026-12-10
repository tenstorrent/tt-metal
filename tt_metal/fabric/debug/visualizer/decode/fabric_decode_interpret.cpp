// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include <hostdevcommon/fabric_common.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::decode {

namespace {

static_assert(sizeof(FabricTelemetry) % sizeof(uint32_t) == 0, "FabricTelemetry is shown raw as whole words");

// A FabricTelemetry of another layout than this build's: its version, and its words as they are.
OtherFabricTelemetryVersion interpret_other_telemetry_version(const FabricTelemetry& value) {
    const auto words = std::bit_cast<std::array<uint32_t, sizeof(FabricTelemetry) / sizeof(uint32_t)>>(value);
    return OtherFabricTelemetryVersion{
        .version = value.static_info.version, .raw = std::vector<uint32_t>(words.begin(), words.end())};
}

// The code profiling timer element `index` holds: the CodeProfilingTimerType whose bit is `index`. Null past a word's
// bits.
std::optional<CodeProfilingTimerType> find_code_profiling_timer(uint32_t index) {
    if (index >= sizeof(uint32_t) * 8) {
        return std::nullopt;
    }
    return static_cast<CodeProfilingTimerType>(uint32_t{1} << index);
}

// An enum value by its name from find_enum_name, or its number when no enumerator names it.
template <typename E>
std::string name_enum_value(E value) {
    return find_enum_name(value).value_or(std::to_string(static_cast<std::underlying_type_t<E>>(value)));
}

}  // namespace

const manifest::Mesh& get_router_mesh(const manifest::ManifestFacts& facts, const manifest::RouterRef& ref) {
    const manifest::Mesh* mesh = manifest::find_mesh(facts, ref.node.mesh_id);
    TT_FATAL(mesh != nullptr, "Fabric decode: the manifest has no mesh {} for a router", *ref.node.mesh_id);
    return *mesh;
}

ByteCounts count_bytes(std::span<const std::byte> bytes) {
    return ByteCounts{
        .size_bytes = bytes.size(),
        .nonzero_bytes =
            static_cast<uint64_t>(std::ranges::count_if(bytes, [](std::byte byte) { return byte != std::byte{0}; }))};
}

ByteCounts Interpreter<std::byte>::interpret_region(
    std::span<const std::byte> elements, const ValueContext& /*context*/) {
    return count_bytes(elements);
}

// Element i of the region is timer bit i. Whether the ERISC has the timer on is the region's analysis.
CodeProfilingTimerView Interpreter<CodeProfilingTimerResult>::interpret(
    const CodeProfilingTimerResult& value, const ValueContext& context) {
    return CodeProfilingTimerView{
        .timer = find_code_profiling_timer(context.element_index),
        .total_cycles = value.total_cycles,
        .num_instances = value.num_instances};
}

Interpreter<FabricTelemetry>::Output Interpreter<FabricTelemetry>::interpret(
    const FabricTelemetry& value, const ValueContext& context) {
    // Another version is another layout, so none of its members can be read by this build's names.
    if (value.static_info.version != context.rank.facts.arch.fabric_telemetry_version) {
        return interpret_other_telemetry_version(value);
    }
    return FabricTelemetryView{
        .static_info = value.static_info,
        .dynamic_info = value.dynamic_info,
        // The kernel writes its EDMStatus into postcode, which the struct holds as a word.
        .postcode = static_cast<EDMStatus>(value.postcode),
        .scratch = std::to_array(value.scratch)};
}

}  // namespace tt::tt_fabric::decode

namespace tt::tt_fabric::visualizer {

Serializer<WorkerXY>::Wire Serializer<WorkerXY>::to_wire(const WorkerXY& value) {
    return decode::WorkerCoordinates{.x = value.x, .y = value.y};
}

uint64_t Serializer<RiscTimestampV2>::to_wire(const RiscTimestampV2& value) { return value.full; }

// The one-bit enumerators set in the mask by name, and the bits none names.
Serializer<DynamicStatistics>::Wire Serializer<DynamicStatistics>::to_wire(DynamicStatistics value) {
    using Underlying = std::underlying_type_t<DynamicStatistics>;
    const auto bits = static_cast<Underlying>(value);
    Underlying named_bits = 0;
    Wire out{.value = bits};
    for (const DynamicStatistics flag : enchantum::values<DynamicStatistics>) {
        const auto flag_bits = static_cast<Underlying>(flag);
        if (std::has_single_bit(flag_bits) && (bits & flag_bits) != 0) {
            out.names.push_back(*decode::find_enum_name(flag));
            named_bits |= flag_bits;
        }
    }
    if (const auto unnamed_bits = static_cast<Underlying>(bits & ~named_bits); unnamed_bits != 0) {
        out.unnamed_bits = unnamed_bits;
    }
    return out;
}

Serializer<erisc::datamover::handshake::handshake_info_t>::Wire
Serializer<erisc::datamover::handshake::handshake_info_t>::to_wire(
    const erisc::datamover::handshake::handshake_info_t& value) {
    return decode::HandshakeInfoView{
        .local_value = value.local_value,
        .neighbor_mesh_id = value.neighbor_mesh_id,
        .neighbor_device_id = value.neighbor_device_id,
        .padding0 = value.padding0,
        .padding = std::to_array(value.padding),
        .scratch = std::to_array(value.scratch)};
}

Serializer<DynamicInfo>::Wire Serializer<DynamicInfo>::to_wire(const DynamicInfo& value) {
    return decode::DynamicInfoView{
        .tx_bandwidth = value.tx_bandwidth, .rx_bandwidth = value.rx_bandwidth, .erisc = std::to_array(value.erisc)};
}

// Only what is the router core's own: the rest of the table is the chip's, written by make_chip_routing_table_json.
Serializer<routing_l1_info_t>::Wire Serializer<routing_l1_info_t>::to_wire(const routing_l1_info_t& value) {
    return decode::RouterStateView{.state = value.state_manager.state, .command = value.state_manager.command};
}

std::string Serializer<EDMStatus>::to_wire(EDMStatus value) { return decode::name_enum_value(value); }

std::string Serializer<EriscSyncStep>::to_wire(EriscSyncStep value) { return decode::name_enum_value(value); }

}  // namespace tt::tt_fabric::visualizer
