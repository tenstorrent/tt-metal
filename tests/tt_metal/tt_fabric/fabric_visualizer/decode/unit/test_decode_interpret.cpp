// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The primary interpreter's walk, interpreters that need more than their value, and the analyses beside them: each
// reads what it needs from the value's context, or the slot's location, built as the walk builds it, against the
// manifest's hand-built facts. No device.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

#include "../../manifest/support/manifest_test_facts.hpp"

namespace tt::tt_fabric::decode {
namespace {

// Types for the walk's cases, so each test names the case it covers rather than a kernel struct's members.
enum class WalkColor : uint8_t { RED = 1, GREEN = 2 };

struct WalkStruct {
    uint32_t word;
    WalkColor color;
    std::array<std::array<uint8_t, 2>, 2> nested_array;
    // WorkerXY has its own interpreter.
    WorkerXY xy;
};

struct WalkWithConstructor {
    WalkWithConstructor() : word(0) {}
    uint32_t word;
};

union WalkUnion {
    uint64_t full;
    uint32_t halves[2];
};

struct WalkWithFloat {
    uint32_t word;
    float ratio;
};

// make_facts' rank: router E0 on M0/C0, a 1D run whose header is LowLatencyPacketHeaderT<0>.
class DecodeInterpretTest : public ::testing::Test {
protected:
    // The context of element `element_index` of E0's region at `path`. The facts must not change after the first
    // call, which builds the mesh geometry from them.
    ValueContext make_context(std::string_view path, uint32_t element_index = 0) {
        return ValueContext{
            .rank = get_rank(), .mesh = facts_.meshes.at(0), .path = path, .element_index = element_index};
    }

    // Where E0's ring buffer at `path` is, under the same rule as make_context.
    SlotLocation make_slot_location(std::string_view path) {
        return SlotLocation{.rank = get_rank(), .router = get_router(), .router_ref = router_ref_, .path = path};
    }

    const RankContext& get_rank() {
        if (!geometry_.has_value()) {
            geometry_.emplace(facts_);
            rank_.emplace(RankContext{.facts = facts_, .geometry = *geometry_});
        }
        return *rank_;
    }

    manifest::Router& get_router() { return manifest::get_router(facts_, "M0/C0/E0"); }

    const manifest::RouterRef router_ref_{
        .node = FabricNodeId(MeshId{0}, 0), .key = {.direction = eth_chan_directions::EAST}};

    manifest::ManifestFacts facts_ = manifest::make_facts();
    std::optional<MeshGeometry> geometry_;
    std::optional<RankContext> rank_;
};

// A header never written: all zero bytes, as decode reads a slot. The header has no default constructor.
LowLatencyPacketHeaderT<0> make_unwritten_header() {
    return std::bit_cast<LowLatencyPacketHeaderT<0>>(std::array<std::byte, sizeof(LowLatencyPacketHeaderT<0>)>{});
}

// A 1D header that writes on the first router that reads it.
LowLatencyPacketHeaderT<0> make_write_here_header() {
    LowLatencyPacketHeaderT<0> header = make_unwritten_header();
    header.payload_size_bytes = 16;
    header.routing_fields.value = RoutingFieldsConstants::LowLatency::WRITE_ONLY;
    return header;
}

TEST_F(DecodeInterpretTest, CodeProfilingTimerIsNamedByItsElement) {
    get_router().fields.at(0).code_profiling_timers = 0b1;
    const std::string path = manifest::format_fields_member_region_path("", 0, "code_profiling");
    const json out =
        Interpreter<CodeProfilingTimerResult>::make_json(CodeProfilingTimerResult{}, make_context(path, 0));

    EXPECT_EQ(out.at("timer").at("name"), "receiver_channel_forward");
    // Whether the ERISC has the timer on is the region's analysis, not the value's.
    EXPECT_FALSE(out.contains("enabled"));
}

TEST_F(DecodeInterpretTest, CodeProfilingTimersEnabledByTheEriscsField) {
    for (manifest::RouterFields& fields : get_router().fields) {
        fields.code_profiling.reset();
    }
    get_router().fields.at(0).code_profiling_timers = 0b10;
    get_router().fields.at(0).code_profiling = manifest::register_l1_region<CodeProfilingTimerResult>(0x2000, 3);

    const std::vector<EriscCodeProfilingTimers> timers = find_enabled_code_profiling_timers(get_router());

    ASSERT_EQ(timers.size(), 1u);
    EXPECT_EQ(timers[0].erisc, 0u);
    EXPECT_EQ(timers[0].enabled, (std::vector<bool>{false, true, false}));
    EXPECT_EQ(make_code_profiling_timers_json(timers[0]), json({{"enabled", {false, true, false}}}));
}

TEST_F(DecodeInterpretTest, TelemetryStatisticsWrittenByTheEriscsFields) {
    for (manifest::RouterFields& fields : get_router().fields) {
        fields.telemetry_enabled = false;
    }
    get_router().fields.at(0).telemetry_enabled = true;
    get_router().fields.at(0).telemetry_stats_mask = DynamicStatistics::BANDWIDTH | DynamicStatistics::HEARTBEAT_TX;

    const TelemetryStatistics statistics = find_written_telemetry_statistics(get_router());

    EXPECT_TRUE(statistics.bandwidth);
    ASSERT_EQ(statistics.erisc.size(), 2u);
    EXPECT_FALSE(statistics.erisc[0].router_state);
    EXPECT_TRUE(statistics.erisc[0].tx_heartbeat);
    EXPECT_FALSE(statistics.erisc[0].rx_heartbeat);
    // ERISC 1 has telemetry off, or the router has no ERISC 1.
    EXPECT_FALSE(statistics.erisc[1].tx_heartbeat);
}

TEST_F(DecodeInterpretTest, TelemetryShowsEveryStatisticAsRead) {
    // No ERISC writes any statistic, and the interpreter still shows each one as read.
    for (manifest::RouterFields& fields : get_router().fields) {
        fields.telemetry_enabled = false;
    }
    FabricTelemetry value{};
    value.static_info.version = facts_.arch.fabric_telemetry_version;
    value.dynamic_info.erisc[0].tx_heartbeat.full = 5;

    const json out = Interpreter<FabricTelemetry>::make_json(value, make_context("l1_areas/fabric_telemetry"));

    EXPECT_EQ(out.at("dynamic_info").at("erisc").at(0).at("tx_heartbeat"), 5);
    EXPECT_FALSE(out.at("dynamic_info").at("tx_bandwidth").is_null());
}

TEST_F(DecodeInterpretTest, TelemetryShowsItsMaskAndPostcodeNamed) {
    FabricTelemetry value{};
    value.static_info.version = facts_.arch.fabric_telemetry_version;
    value.static_info.supported_stats = static_cast<DynamicStatistics>(ROUTER_STATE | BANDWIDTH | 0x40);
    value.dynamic_info.tx_bandwidth.elapsed_cycles.full = uint64_t{1} << 40;
    value.postcode = 3;

    const json out = Interpreter<FabricTelemetry>::make_json(value, make_context("l1_areas/fabric_telemetry"));

    // supported_stats is a mask: each statistic set in it by name, and the bit none names.
    const json& supported_stats = out.at("static_info").at("supported_stats");
    EXPECT_EQ(supported_stats.at("names"), json::array({"router_state", "bandwidth"}));
    EXPECT_EQ(supported_stats.at("unnamed_bits"), 0x40);
    // A timestamp is its whole 64-bit word.
    EXPECT_EQ(out.at("dynamic_info").at("tx_bandwidth").at("elapsed_cycles"), uint64_t{1} << 40);
    // postcode is the kernel's EDMStatus.
    EXPECT_EQ(out.at("postcode").at("value"), 3);
}

TEST_F(DecodeInterpretTest, ReceiverSlotsPathStartsAtItsOwnRouter) {
    const std::string path =
        manifest::format_channel_region_path({.is_receiver = true, .vc = 0, .channel = 0}) + "/ring_buffer";
    const json nodes = make_header_path_json(make_write_here_header(), make_slot_location(path));

    ASSERT_TRUE(nodes.is_array());
    ASSERT_EQ(nodes.size(), 1u);
    EXPECT_EQ(nodes[0].at("router"), "M0/C0/E0");
    EXPECT_EQ(nodes[0].at("vc"), 0);
    EXPECT_EQ(nodes[0].at("delivers"), true);
}

TEST_F(DecodeInterpretTest, SlotOutsideAChannelHasNoPath) {
    EXPECT_TRUE(make_header_path_json(make_write_here_header(), make_slot_location("leftover_l1")).is_null());
}

TEST_F(DecodeInterpretTest, HeaderShowsItsRouteAndNoPath) {
    const std::string path =
        manifest::format_channel_region_path({.is_receiver = true, .vc = 0, .channel = 0}) + "/ring_buffer";
    const json out = Interpreter<LowLatencyPacketHeaderT<0>>::make_json(make_write_here_header(), make_context(path));

    EXPECT_FALSE(out.at("route").is_null());
    // Where the route takes the packet is the ring buffer's analysis, not the header's.
    EXPECT_FALSE(out.contains("path"));
}

TEST_F(DecodeInterpretTest, UnwrittenSlotIsShownAndNotWritten) {
    const LowLatencyPacketHeaderT<0> header = make_unwritten_header();
    const std::string path =
        manifest::format_channel_region_path({.is_receiver = true, .vc = 0, .channel = 0}) + "/ring_buffer";

    // The interpreter shows the zeros as read; whether a packet was ever written there is the analysis's.
    EXPECT_TRUE(Interpreter<LowLatencyPacketHeaderT<0>>::make_json(header, make_context(path)).is_object());
    EXPECT_FALSE(is_slot_written(header));
    EXPECT_TRUE(is_slot_written(make_write_here_header()));
}

TEST_F(DecodeInterpretTest, WalkShowsAStructAsEachMemberByItsName) {
    WalkStruct value{};
    value.word = 7;
    value.color = WalkColor::GREEN;
    value.nested_array[1][0] = 4;
    value.xy = WorkerXY(5, 6);

    const json out = Interpreter<WalkStruct>::make_json(value, make_context("x"));

    // Every member, in declaration order.
    std::vector<std::string> keys;
    for (const auto& [key, member] : out.items()) {
        keys.push_back(key);
    }
    EXPECT_EQ(keys, (std::vector<std::string>{"word", "color", "nested_array", "xy"}));
    EXPECT_EQ(out.at("word"), 7);
    EXPECT_EQ(out.at("color"), (json{{"value", 2}, {"name", "green"}}));
    // A std::array is a list, an array of arrays a list of lists.
    EXPECT_EQ(out.at("nested_array"), json::array({json::array({0, 0}), json::array({4, 0})}));
    // A member whose type has its own interpreter is shown by it.
    EXPECT_EQ(out.at("xy"), (json{{"x", 5}, {"y", 6}}));
}

TEST_F(DecodeInterpretTest, WalkShowsACArrayAsAList) {
    const uint16_t value[2] = {0, 3};

    EXPECT_EQ(Interpreter<uint16_t[2]>::make_json(value, make_context("x")), json::array({0, 3}));
}

TEST_F(DecodeInterpretTest, WalkShowsAnEnumValueNoEnumeratorHasWithANullName) {
    const json out = Interpreter<WalkColor>::make_json(static_cast<WalkColor>(9), make_context("x"));

    EXPECT_EQ(out, (json{{"value", 9}, {"name", nullptr}}));
}

// The walk refuses what it can't show, so the registry check fails the build for it.
static_assert(Walkable<WalkStruct>);
static_assert(!Walkable<WalkUnion>);
static_assert(!Walkable<WalkWithConstructor>);
static_assert(!Walkable<float>);
static_assert(!Walkable<WalkWithFloat>, "A struct is walkable only when every member is");

TEST_F(DecodeInterpretTest, RouterMeshIsFoundByItsRef) {
    EXPECT_EQ(&get_router_mesh(facts_, router_ref_), &facts_.meshes.at(0));
}

}  // namespace
}  // namespace tt::tt_fabric::decode
