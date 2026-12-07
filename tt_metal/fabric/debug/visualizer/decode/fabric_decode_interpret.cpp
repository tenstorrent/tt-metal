// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <iterator>
#include <type_traits>
#include <variant>
#include <vector>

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

// A C array member, as a JSON array.
template <typename T, size_t N>
json make_array_json(const T (&values)[N]) {
    return json(std::vector<T>(std::begin(values), std::end(values)));
}

// A 64-bit timestamp or counter the kernel keeps as two words.
uint64_t read_timestamp(const RiscTimestampV2& timestamp) { return timestamp.full; }

json make_bandwidth_json(const BandwidthTelemetry& bandwidth) {
    json out;
    out["elapsed_active_cycles"] = read_timestamp(bandwidth.elapsed_active_cycles);
    out["elapsed_cycles"] = read_timestamp(bandwidth.elapsed_cycles);
    out["num_words_sent"] = bandwidth.num_words_sent;
    out["num_packets_sent"] = bandwidth.num_packets_sent;
    return out;
}

// One ERISC's entry: each statistic as read. Which of them the ERISC writes is the area's analysis.
json make_erisc_dynamic_entry_json(const EriscDynamicEntry& entry) {
    json out;
    out["router_state"] = detail::make_enum_json(entry.router_state);
    out["tx_heartbeat"] = read_timestamp(entry.tx_heartbeat);
    out["rx_heartbeat"] = read_timestamp(entry.rx_heartbeat);
    return out;
}

json make_static_info_json(const StaticInfo& info) {
    json out;
    out["version"] = info.version;
    out["mesh_id"] = info.mesh_id;
    out["neighbor_mesh_id"] = info.neighbor_mesh_id;
    out["device_id"] = info.device_id;
    out["neighbor_device_id"] = info.neighbor_device_id;
    out["direction"] = info.direction;
    out["supported_stats"] = make_flags_json(info.supported_stats);
    out["fabric_config"] = info.fabric_config;
    return out;
}

// The dynamic statistics, each as read.
json make_dynamic_info_json(const DynamicInfo& info) {
    json out;
    out["tx_bandwidth"] = make_bandwidth_json(info.tx_bandwidth);
    out["rx_bandwidth"] = make_bandwidth_json(info.rx_bandwidth);
    json eriscs = json::array();
    for (const EriscDynamicEntry& entry : info.erisc) {
        eriscs.push_back(make_erisc_dynamic_entry_json(entry));
    }
    out["erisc"] = std::move(eriscs);
    return out;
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

json Interpreter<uint32_t>::make_json(uint32_t value, const ValueContext& /*context*/) { return json(value); }

json Interpreter<std::byte>::make_region_json(
    std::span<const std::byte> elements, const ValueContext& /*context*/) {
    return summarize_bytes(elements);
}

json Interpreter<EDMStatus>::make_json(EDMStatus value, const ValueContext& /*context*/) {
    return detail::make_enum_json(value);
}

json Interpreter<TerminationSignal>::make_json(TerminationSignal value, const ValueContext& /*context*/) {
    return detail::make_enum_json(value);
}

json Interpreter<connection_interface::ConnectionValue>::make_json(
    connection_interface::ConnectionValue value, const ValueContext& /*context*/) {
    return detail::make_enum_json(value);
}

json Interpreter<CoordinatedEriscContextSwitchState>::make_json(
    CoordinatedEriscContextSwitchState value, const ValueContext& /*context*/) {
    return detail::make_enum_json(value);
}

json Interpreter<erisc::datamover::handshake::handshake_info_t>::make_json(
    const erisc::datamover::handshake::handshake_info_t& value, const ValueContext& /*context*/) {
    json out;
    out["local_value"] = value.local_value;
    out["neighbor_mesh_id"] = value.neighbor_mesh_id;
    out["neighbor_device_id"] = value.neighbor_device_id;
    out["scratch"] = make_array_json(value.scratch);
    return out;
}

json Interpreter<SenderChannelProducerCursor>::make_json(
    const SenderChannelProducerCursor& value, const ValueContext& /*context*/) {
    json out;
    out["write_counter"] = value.write_counter;
    out["write_index"] = value.write_index;
    return out;
}

json Interpreter<EDMChannelWorkerLocationInfo>::make_json(
    const EDMChannelWorkerLocationInfo& value, const ValueContext& /*context*/) {
    json out;
    out["worker_semaphore_address"] = value.worker_semaphore_address;
    out["worker_teardown_semaphore_address"] = value.worker_teardown_semaphore_address;
    out["worker_xy"] = {{"x", value.worker_xy.x}, {"y", value.worker_xy.y}};
    out["edm_read_counter"] = value.edm_read_counter;
    return out;
}

json Interpreter<ChannelTrimmingOverrides>::make_json(
    const ChannelTrimmingOverrides& value, const ValueContext& /*context*/) {
    json out;
    out["sender_channel_min_packet_size_seen_bytes_by_vc"] = value.sender_channel_min_packet_size_seen_bytes_by_vc;
    out["sender_channel_max_packet_size_seen_bytes_by_vc"] = value.sender_channel_max_packet_size_seen_bytes_by_vc;
    out["sender_channel_used_bitfield_by_vc"] = value.sender_channel_used_bitfield_by_vc;
    out["sender_channel_forwarded_to_bitfield_by_vc"] = value.sender_channel_forwarded_to_bitfield_by_vc;
    out["receiver_channel_data_forwarded_bitfield_by_vc"] = value.receiver_channel_data_forwarded_bitfield_by_vc;
    out["used_noc_send_type_by_vc_bitfield"] = value.used_noc_send_type_by_vc_bitfield;
    return out;
}

// Element i of the region is timer bit i. Whether the ERISC has the timer on is the region's analysis.
json Interpreter<CodeProfilingTimerResult>::make_json(
    const CodeProfilingTimerResult& value, const ValueContext& context) {
    json out;
    out["timer"] = make_code_profiling_timer_json(context.element_index);
    out["total_cycles"] = value.total_cycles;
    out["num_instances"] = value.num_instances;
    return out;
}

json Interpreter<FabricTelemetry>::make_json(const FabricTelemetry& value, const ValueContext& context) {
    // Another version is another layout, so none of its members can be read by this build's names.
    if (value.static_info.version != context.rank.facts.arch.fabric_telemetry_version) {
        return make_raw_telemetry_json(value);
    }
    json out;
    out["static_info"] = make_static_info_json(value.static_info);
    out["dynamic_info"] = make_dynamic_info_json(value.dynamic_info);
    out["postcode"] = detail::make_enum_json(static_cast<EDMStatus>(value.postcode));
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
