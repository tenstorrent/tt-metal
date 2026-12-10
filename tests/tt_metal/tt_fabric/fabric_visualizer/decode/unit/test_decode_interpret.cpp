// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// How decode shows a value: kernel structs as the serializer writes them, the kernel types' Serializers, the
// interpreters that need the value's context, and the analyses beside them, each against the manifest's hand-built
// facts. What each value is shown as is checked against describe_interpreted. No device.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_describe.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_type_registry.hpp"

#include "../../manifest/support/manifest_test_facts.hpp"

namespace tt::tt_fabric::decode {
namespace {

// Types for the cases of a kernel struct, so each test names the case it covers rather than a kernel struct's members.
enum class KernelColor : uint8_t { RED = 1, GREEN = 2 };

struct KernelStruct {
    uint32_t word;
    KernelColor color;
    std::array<std::array<uint8_t, 2>, 2> nested_array;
    // WorkerXY has its own Serializer.
    WorkerXY xy;
};

struct KernelStructWithConstructor {
    KernelStructWithConstructor() : word(0) {}
    uint32_t word;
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
    SlotLocation make_slot_location(const manifest::RegionPathChannel& channel) {
        return SlotLocation{.rank = get_rank(), .router = get_router(), .router_ref = router_ref_, .channel = channel};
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

// A T of all zero bytes, as decode reads an unwritten region. A header has no default constructor.
template <typename T>
T make_zero_value() {
    return std::bit_cast<T>(std::array<std::byte, sizeof(T)>{});
}

// A header never written.
LowLatencyPacketHeaderT<0> make_unwritten_header() { return make_zero_value<LowLatencyPacketHeaderT<0>>(); }

// What `written` holds matches what describe_interpreted<T> says T's interpreter shows.
template <typename T>
void expect_interpreted_as_described(const json& written) {
    visualizer::DescribedType described;
    described.root = describe_interpreted<T>(described.definitions);
    EXPECT_EQ(
        visualizer::find_description_mismatches(written, described.root, described.definitions),
        std::vector<std::string>{})
        << written.dump();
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
    const json out = make_interpreted_json(CodeProfilingTimerResult{}, make_context(path, 0));

    EXPECT_EQ(out.at("timer"), "receiver_channel_forward");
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
    EXPECT_EQ(timers[0].analysis.enabled, (std::vector<bool>{false, true, false}));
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

    const json out = make_interpreted_json(value, make_context("l1_areas/fabric_telemetry"));

    EXPECT_EQ(out.at("dynamic_info").at("erisc").at(0).at("tx_heartbeat"), 5);
    EXPECT_FALSE(out.at("dynamic_info").at("tx_bandwidth").is_null());
}

TEST_F(DecodeInterpretTest, TelemetryShowsItsMaskAndPostcodeNamed) {
    FabricTelemetry value{};
    value.static_info.version = facts_.arch.fabric_telemetry_version;
    value.static_info.supported_stats = static_cast<DynamicStatistics>(ROUTER_STATE | BANDWIDTH | 0x40);
    value.dynamic_info.tx_bandwidth.elapsed_cycles.full = uint64_t{1} << 40;
    value.postcode = 3;

    const json out = make_interpreted_json(value, make_context("l1_areas/fabric_telemetry"));

    // supported_stats is a mask: each statistic set in it by name, and the bit none names.
    const json& supported_stats = out.at("static_info").at("supported_stats");
    EXPECT_EQ(supported_stats.at("names"), json::array({"router_state", "bandwidth"}));
    EXPECT_EQ(supported_stats.at("unnamed_bits"), 0x40);
    // A timestamp is its whole 64-bit word.
    EXPECT_EQ(out.at("dynamic_info").at("tx_bandwidth").at("elapsed_cycles"), uint64_t{1} << 40);
    // postcode is the kernel's EDMStatus: its name, or, as here, a value no enumerator names, its number.
    EXPECT_EQ(out.at("postcode"), "3");
}

TEST_F(DecodeInterpretTest, ReceiverSlotsPathStartsAtItsOwnRouter) {
    const std::vector<PathNode> nodes =
        trace_header_path(make_write_here_header(), make_slot_location({.is_receiver = true, .vc = 0, .channel = 0}));

    ASSERT_EQ(nodes.size(), 1u);
    const Hop* hop = std::get_if<Hop>(&nodes[0]);
    ASSERT_NE(hop, nullptr);
    ASSERT_TRUE(hop->router.has_value());
    EXPECT_EQ(manifest::router_path(*hop->router), "M0/C0/E0");
    EXPECT_EQ(hop->vc, 0u);
    EXPECT_TRUE(hop->delivers);
}

TEST_F(DecodeInterpretTest, HeaderShowsItsRouteAndNoPath) {
    const std::string path =
        manifest::format_channel_region_path({.is_receiver = true, .vc = 0, .channel = 0}) + "/ring_buffer";
    const json out = make_interpreted_json(make_write_here_header(), make_context(path));

    EXPECT_FALSE(out.at("route").is_null());
    // Where the route takes the packet is the ring buffer's analysis, not the header's.
    EXPECT_FALSE(out.contains("path"));
}

TEST_F(DecodeInterpretTest, UnwrittenSlotIsShownAndNotWritten) {
    const LowLatencyPacketHeaderT<0> header = make_unwritten_header();
    const std::string path =
        manifest::format_channel_region_path({.is_receiver = true, .vc = 0, .channel = 0}) + "/ring_buffer";

    // The interpreter shows the zeros as read; whether a packet was ever written there is the analysis's.
    EXPECT_TRUE(make_interpreted_json(header, make_context(path)).is_object());
    EXPECT_FALSE(is_slot_written(header));
    EXPECT_TRUE(is_slot_written(make_write_here_header()));
}

TEST_F(DecodeInterpretTest, KernelStructIsWrittenAsEachMemberByItsName) {
    KernelStruct value{};
    value.word = 7;
    value.color = KernelColor::GREEN;
    value.nested_array[1][0] = 4;
    value.xy = WorkerXY(5, 6);

    const json out = make_interpreted_json(value, make_context("x"));

    // Every member, in declaration order.
    std::vector<std::string> keys;
    for (const auto& [key, member] : out.items()) {
        keys.push_back(key);
    }
    EXPECT_EQ(keys, (std::vector<std::string>{"word", "color", "nested_array", "xy"}));
    EXPECT_EQ(out.at("word"), 7);
    EXPECT_EQ(out.at("color"), "green");
    // A std::array is a list, an array of arrays a list of lists.
    EXPECT_EQ(out.at("nested_array"), json::array({json::array({0, 0}), json::array({4, 0})}));
    // A member whose type has its own Serializer is written by it.
    EXPECT_EQ(out.at("xy"), (json{{"x", 5}, {"y", 6}}));
}

TEST_F(DecodeInterpretTest, EnumValueNoEnumeratorHasIsItsNumber) {
    EXPECT_EQ(make_interpreted_json(static_cast<KernelColor>(9), make_context("x")), "9");
}

// What has no serializer rule and no Interpreter fails the registry check.
static_assert(Interpretable<KernelStruct>);
static_assert(!Interpretable<KernelStructWithConstructor>);
static_assert(!Interpretable<float>);

// Every registered type, on a zero value, is shown as describe_interpreted says: as the serializer describes the type,
// or its Interpreter's Output.
TEST_F(DecodeInterpretTest, EveryRegisteredTypeIsShownAsDescribed) {
    const ValueContext context = make_context("x");
    [&]<typename... Types>(manifest::TypeList<Types...> /*types*/) {
        const auto check = [&]<typename T>(std::type_identity<T> /*type*/) {
            SCOPED_TRACE(manifest::get_manifest_type_name<T>());
            if constexpr (has_region_interpreter<T>) {
                const std::array<T, 3> elements{};
                expect_interpreted_as_described<T>(
                    visualizer::write_json(Interpreter<T>::interpret_region(elements, context)));
            } else if constexpr (!manifest::is_in_list_v<T, manifest::PacketHeaderTypes>) {
                // A packet header's command and route are JSON until they're structs, so not described yet.
                expect_interpreted_as_described<T>(make_interpreted_json(make_zero_value<T>(), context));
            }
        };
        (check(std::type_identity<Types>{}), ...);
    }(manifest::RegisteredTypes{});
}

// The shapes a zero value doesn't reach: a mask with bits no statistic names, telemetry of this build's version, a
// timer past a word's bits, an enum value no enumerator has, and a kernel struct with a member that has a Serializer.
TEST_F(DecodeInterpretTest, EachShapeOfAnInterpreterIsShownAsDescribed) {
    expect_interpreted_as_described<DynamicStatistics>(
        make_interpreted_json(static_cast<DynamicStatistics>(ROUTER_STATE | 0x40), make_context("x")));

    FabricTelemetry telemetry{};
    telemetry.static_info.version = facts_.arch.fabric_telemetry_version;
    telemetry.static_info.supported_stats = BANDWIDTH;
    telemetry.postcode = 0x1234;
    const json shown = make_interpreted_json(telemetry, make_context("l1_areas/fabric_telemetry"));
    EXPECT_EQ(shown.at("kind"), "fabric_telemetry_view");
    expect_interpreted_as_described<FabricTelemetry>(shown);
    telemetry.static_info.version += 1;
    const json other_version = make_interpreted_json(telemetry, make_context("l1_areas/fabric_telemetry"));
    EXPECT_EQ(other_version.at("kind"), "other_fabric_telemetry_version");
    expect_interpreted_as_described<FabricTelemetry>(other_version);

    const json past_the_bits = make_interpreted_json(CodeProfilingTimerResult{}, make_context("x", 40));
    EXPECT_TRUE(past_the_bits.at("timer").is_null());
    expect_interpreted_as_described<CodeProfilingTimerResult>(past_the_bits);

    expect_interpreted_as_described<KernelColor>(make_interpreted_json(static_cast<KernelColor>(9), make_context("x")));

    KernelStruct kernel_struct{};
    kernel_struct.color = KernelColor::GREEN;
    kernel_struct.xy = WorkerXY(5, 6);
    expect_interpreted_as_described<KernelStruct>(make_interpreted_json(kernel_struct, make_context("x")));
}

TEST_F(DecodeInterpretTest, RouterMeshIsFoundByItsRef) {
    EXPECT_EQ(&get_router_mesh(facts_, router_ref_), &facts_.meshes.at(0));
}

}  // namespace
}  // namespace tt::tt_fabric::decode
