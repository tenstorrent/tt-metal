// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <type_traits>
#include <variant>

#include <hostdevcommon/fabric_common.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::decode {

namespace {

// A bitmask of a flag enum's enumerators: its number, the names of the one-bit enumerators set in it, and, only when
// some are set, the bits no enumerator names.
template <typename E>
json make_flags_json(E value) {
    using Underlying = std::underlying_type_t<E>;
    const auto bits = static_cast<Underlying>(value);
    Underlying named_bits = 0;
    json names = json::array();
    for (const E flag : enchantum::values<E>) {
        const auto flag_bits = static_cast<Underlying>(flag);
        if (std::has_single_bit(flag_bits) && (bits & flag_bits) != 0) {
            names.push_back(*find_enum_name(flag));
            named_bits |= flag_bits;
        }
    }
    json out;
    out["value"] = bits;
    out["names"] = std::move(names);
    if (const auto unnamed_bits = static_cast<Underlying>(bits & ~named_bits); unnamed_bits != 0) {
        out["unnamed_bits"] = unnamed_bits;
    }
    return out;
}

// One member of a struct whose members are listed by hand, through its own type's interpreter, as the walk shows it.
template <typename T>
json make_member_json(const T& member, const ValueContext& context) {
    return Interpreter<T>::make_json(member, context);
}

static_assert(sizeof(FabricTelemetry) % sizeof(uint32_t) == 0, "FabricTelemetry is shown raw as whole words");

// A FabricTelemetry of another layout than this build's: its version, and its words as they are.
json make_raw_telemetry_json(const FabricTelemetry& value) {
    const auto words = std::bit_cast<std::array<uint32_t, sizeof(FabricTelemetry) / sizeof(uint32_t)>>(value);
    json out;
    out["version"] = value.static_info.version;
    out["raw"] = words;
    return out;
}

// The code profiling timer element `index` holds: the CodeProfilingTimerType whose bit is `index`.
json make_code_profiling_timer_json(uint32_t index) {
    if (index >= sizeof(uint32_t) * 8) {
        return json(nullptr);
    }
    return detail::make_enum_json(static_cast<CodeProfilingTimerType>(uint32_t{1} << index));
}

}  // namespace

const manifest::Mesh& get_router_mesh(const manifest::ManifestFacts& facts, const manifest::RouterRef& ref) {
    const manifest::Mesh* mesh = manifest::find_mesh(facts, ref.node.mesh_id);
    TT_FATAL(mesh != nullptr, "Fabric decode: the manifest has no mesh {} for a router", *ref.node.mesh_id);
    return *mesh;
}

json summarize_bytes(std::span<const std::byte> bytes) {
    json out;
    out["size_bytes"] = bytes.size();
    out["nonzero_bytes"] = std::ranges::count_if(bytes, [](std::byte byte) { return byte != std::byte{0}; });
    return out;
}

json Interpreter<std::byte>::make_region_json(
    std::span<const std::byte> elements, const ValueContext& /*context*/) {
    return summarize_bytes(elements);
}

json Interpreter<WorkerXY>::make_json(const WorkerXY& value, const ValueContext& /*context*/) {
    json out;
    out["x"] = value.x;
    out["y"] = value.y;
    return out;
}

// Element i of the region is timer bit i. Whether the ERISC has the timer on is the region's analysis.
json Interpreter<CodeProfilingTimerResult>::make_json(
    const CodeProfilingTimerResult& value, const ValueContext& context) {
    json out;
    out["timer"] = make_code_profiling_timer_json(context.element_index);
    out.update(detail::make_struct_members_json(value, context));
    return out;
}

json Interpreter<RiscTimestampV2>::make_json(const RiscTimestampV2& value, const ValueContext& /*context*/) {
    return json(value.full);
}

json Interpreter<DynamicStatistics>::make_json(DynamicStatistics value, const ValueContext& /*context*/) {
    return make_flags_json(value);
}

json Interpreter<erisc::datamover::handshake::handshake_info_t>::make_json(
    const erisc::datamover::handshake::handshake_info_t& value, const ValueContext& context) {
    json out;
    out["local_value"] = make_member_json(value.local_value, context);
    out["neighbor_mesh_id"] = make_member_json(value.neighbor_mesh_id, context);
    out["neighbor_device_id"] = make_member_json(value.neighbor_device_id, context);
    out["padding0"] = make_member_json(value.padding0, context);
    out["padding"] = make_member_json(value.padding, context);
    out["scratch"] = make_member_json(value.scratch, context);
    return out;
}

json Interpreter<DynamicInfo>::make_json(const DynamicInfo& value, const ValueContext& context) {
    json out;
    out["tx_bandwidth"] = make_member_json(value.tx_bandwidth, context);
    out["rx_bandwidth"] = make_member_json(value.rx_bandwidth, context);
    out["erisc"] = make_member_json(value.erisc, context);
    return out;
}

json Interpreter<FabricTelemetry>::make_json(const FabricTelemetry& value, const ValueContext& context) {
    // Another version is another layout, so none of its members can be read by this build's names.
    if (value.static_info.version != context.rank.facts.arch.fabric_telemetry_version) {
        return make_raw_telemetry_json(value);
    }
    json out;
    out["static_info"] = make_member_json(value.static_info, context);
    out["dynamic_info"] = make_member_json(value.dynamic_info, context);
    // The kernel writes its EDMStatus into postcode, which the struct holds as a word.
    out["postcode"] = detail::make_enum_json(static_cast<EDMStatus>(value.postcode));
    out["scratch"] = make_member_json(value.scratch, context);
    return out;
}

// Only what is the router core's own: the rest of the table is the chip's, written by make_chip_routing_table_json.
json Interpreter<routing_l1_info_t>::make_json(const routing_l1_info_t& value, const ValueContext& /*context*/) {
    json out;
    out["state"] = detail::make_enum_json(value.state_manager.state);
    out["command"] = detail::make_enum_json(value.state_manager.command);
    return out;
}

}  // namespace tt::tt_fabric::decode
