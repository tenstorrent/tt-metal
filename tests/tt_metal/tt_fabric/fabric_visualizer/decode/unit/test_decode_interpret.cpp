// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// How decode shows values and assembles DecodedFile: kernel structs as the serializer writes them, kernel Serializers,
// Interpreters, DecodedRegion variants, PacketHeaderView commands/routes, ChipRoutingTable, DecodedFile serialization,
// and TypeScript declaration emission. No device.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_header.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_rank.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing_table.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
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
    // The context of element `element_index` on E0's mesh. The facts must not change after the first call, which builds
    // the mesh geometry from them.
    ValueContext make_context(uint32_t element_index = 0) {
        return ValueContext{.rank = get_rank(), .mesh = facts_.meshes.at(0), .element_index = element_index};
    }

    // Where E0's ring buffer is, under the same rule as make_context.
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

// A 1D header that writes on the first router that reads it.
LowLatencyPacketHeaderT<0> make_write_here_header() {
    LowLatencyPacketHeaderT<0> header = make_unwritten_header();
    header.payload_size_bytes = 16;
    header.routing_fields.value = RoutingFieldsConstants::LowLatency::WRITE_ONLY;
    return header;
}

TEST_F(DecodeInterpretTest, CodeProfilingTimerIsNamedByItsElement) {
    get_router().fields.at(0).code_profiling_timers = 0b1;
    const json out = visualizer::write_json(make_decoded_element(CodeProfilingTimerResult{}, make_context(0)));

    EXPECT_EQ(out.at("kind"), "code_profiling_timer_view");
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

TEST_F(DecodeInterpretTest, TelemetryStatisticsGatedByEachEriscsServicedRole) {
    constexpr uint32_t k_all_stats = DynamicStatistics::ROUTER_STATE | DynamicStatistics::BANDWIDTH |
                                     DynamicStatistics::HEARTBEAT_TX | DynamicStatistics::HEARTBEAT_RX;
    manifest::Router& router = get_router();
    // Single-ERISC router runs single_erisc::run (both sides), even when one side's channels are trimmed.
    router.vcs.at(0).receivers.at(0).serviced_by_eriscs.clear();
    router.fields.at(0).telemetry_enabled = true;
    router.fields.at(0).telemetry_stats_mask = k_all_stats;

    const TelemetryStatistics single_erisc = find_written_telemetry_statistics(router);
    EXPECT_TRUE(single_erisc.bandwidth);
    EXPECT_TRUE(single_erisc.erisc[0].router_state);
    EXPECT_TRUE(single_erisc.erisc[0].tx_heartbeat);
    EXPECT_TRUE(single_erisc.erisc[0].rx_heartbeat);
    EXPECT_FALSE(single_erisc.erisc[1].router_state);

    // Two-ERISC router: ERISC 0 services senders, ERISC 1 services receivers, both given the same full mask.
    router.eriscs.push_back(
        manifest::Erisc{.processor = tt::tt_metal::DataMovementProcessor::RISCV_1, .physical_erisc = 1});
    router.fields.push_back(router.fields.at(0));
    router.vcs.at(0).senders.at(0).serviced_by_eriscs = {0};
    router.vcs.at(0).receivers.at(0).serviced_by_eriscs = {1};

    const TelemetryStatistics two_erisc = find_written_telemetry_statistics(router);
    EXPECT_TRUE(two_erisc.bandwidth);
    EXPECT_TRUE(two_erisc.erisc[0].router_state);
    EXPECT_TRUE(two_erisc.erisc[0].tx_heartbeat);
    EXPECT_FALSE(two_erisc.erisc[0].rx_heartbeat);
    EXPECT_TRUE(two_erisc.erisc[1].router_state);
    EXPECT_FALSE(two_erisc.erisc[1].tx_heartbeat);
    EXPECT_TRUE(two_erisc.erisc[1].rx_heartbeat);

    // Two-ERISC router where trimming leaves ERISC 1 idle: ERISC 1 runs run_idle and writes no telemetry.
    router.vcs.at(0).receivers.at(0).serviced_by_eriscs.clear();
    const TelemetryStatistics one_idle = find_written_telemetry_statistics(router);
    EXPECT_TRUE(one_idle.bandwidth);
    EXPECT_TRUE(one_idle.erisc[0].router_state);
    EXPECT_TRUE(one_idle.erisc[0].tx_heartbeat);
    EXPECT_FALSE(one_idle.erisc[1].router_state);
    EXPECT_FALSE(one_idle.erisc[1].tx_heartbeat);
    EXPECT_FALSE(one_idle.erisc[1].rx_heartbeat);

    // Both ERISCs idle: neither writes any telemetry, bandwidth included.
    router.vcs.at(0).senders.at(0).serviced_by_eriscs.clear();
    const TelemetryStatistics both_idle = find_written_telemetry_statistics(router);
    EXPECT_FALSE(both_idle.bandwidth);
    EXPECT_FALSE(both_idle.erisc[0].router_state);
    EXPECT_FALSE(both_idle.erisc[0].tx_heartbeat);
    EXPECT_FALSE(both_idle.erisc[1].router_state);
    EXPECT_FALSE(both_idle.erisc[1].rx_heartbeat);
}

TEST_F(DecodeInterpretTest, TelemetryShowsEveryStatisticAsRead) {
    // No ERISC writes any statistic, and the interpreter still shows each one as read.
    for (manifest::RouterFields& fields : get_router().fields) {
        fields.telemetry_enabled = false;
    }
    FabricTelemetry value{};
    value.static_info.version = facts_.arch.fabric_telemetry_version;
    value.dynamic_info.erisc[0].tx_heartbeat.full = 5;

    const json out = visualizer::write_json(make_decoded_element(value, make_context()));

    EXPECT_EQ(out.at("kind"), "fabric_telemetry_view");
    EXPECT_EQ(out.at("dynamic_info").at("erisc").at(0).at("tx_heartbeat"), 5);
    EXPECT_FALSE(out.at("dynamic_info").at("tx_bandwidth").is_null());
}

TEST_F(DecodeInterpretTest, TelemetryShowsItsMaskAndPostcodeNamed) {
    FabricTelemetry value{};
    value.static_info.version = facts_.arch.fabric_telemetry_version;
    value.static_info.supported_stats = static_cast<DynamicStatistics>(ROUTER_STATE | BANDWIDTH | 0x40);
    value.dynamic_info.tx_bandwidth.elapsed_cycles.full = uint64_t{1} << 40;
    value.postcode = 3;

    const json out = visualizer::write_json(make_decoded_element(value, make_context()));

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
    const Hop* hop = std::get_if<Hop>(nodes.data());
    ASSERT_NE(hop, nullptr);
    ASSERT_TRUE(hop->router.has_value());
    EXPECT_EQ(manifest::router_path(*hop->router), "M0/C0/E0");
    EXPECT_EQ(hop->vc, 0u);
    EXPECT_TRUE(hop->delivers);
}

TEST_F(DecodeInterpretTest, HeaderShowsItsTypedCommandAndRoute) {
    LowLatencyPacketHeaderT<0> header = make_write_here_header();
    header.noc_send_type = NOC_UNICAST_ATOMIC_INC;
    header.command_fields.unicast_seminc.noc_address = 0x1000;
    header.command_fields.unicast_seminc.val = 3;
    header.command_fields.unicast_seminc.flush = true;

    const json out = visualizer::write_json(make_decoded_element(header, make_context()));

    EXPECT_EQ(out.at("kind"), "packet_header_view");
    EXPECT_EQ(out.at("noc_send_type"), "noc_unicast_atomic_inc");
    EXPECT_EQ(out.at("command").at("kind"), "unicast_atomic_inc_command");
    EXPECT_EQ(out.at("command").at("increment"), 3);
    EXPECT_EQ(out.at("command").at("flush"), true);
    EXPECT_EQ(out.at("route").at("kind"), "route1d");
    EXPECT_EQ(out.at("route").at("actions"), json::array({"write_only"}));
    // Where the route takes the packet is the ring buffer's analysis, not the header's.
    EXPECT_FALSE(out.contains("path"));
}

TEST_F(DecodeInterpretTest, Route2dEncodesUnicastAndMulticast) {
    const std::array<uint8_t, 3> buf{
        Routing2DCodec::ACTION_LOCAL_DELIVER,
        Routing2DCodec::ACTION_EAST,
        Routing2DCodec::ACTION_SOUTH,
    };
    const Route2DMaps maps{.y = std::span(buf).subspan(0, 2), .x = std::span(buf).subspan(2, 1)};
    const FabricNodeId dst(MeshId{1}, 4);

    const json unicast = visualizer::write_json(decode_2d_route(maps, dst, {0, 0, 0, 0}));
    EXPECT_EQ(unicast.at("dst"), "M1/C4");
    EXPECT_TRUE(unicast.at("mcast").is_null());
    EXPECT_EQ(unicast.at("y"), json::array({json::array({"action_local_deliver"}), json::array({"action_east"})}));
    EXPECT_EQ(unicast.at("x"), json::array({json::array({"action_south"})}));

    const json mcast = visualizer::write_json(decode_2d_route(maps, dst, {2, 0, 1, 0}));
    EXPECT_EQ(mcast.at("mcast"), (json{{"east", 2}, {"west", 0}, {"north", 1}, {"south", 0}}));
}

TEST_F(DecodeInterpretTest, UnwrittenSlotIsShownAndNotWritten) {
    const LowLatencyPacketHeaderT<0> header = make_unwritten_header();

    // The interpreter shows the zeros as read; whether a packet was ever written there is the analysis's.
    EXPECT_TRUE(visualizer::write_json(make_decoded_element(header, make_context())).is_object());
    EXPECT_FALSE(is_slot_written(header));
    EXPECT_TRUE(is_slot_written(make_write_here_header()));
}

TEST_F(DecodeInterpretTest, KernelStructIsWrittenAsEachMemberByItsName) {
    KernelStruct value{};
    value.word = 7;
    value.color = KernelColor::GREEN;
    value.nested_array[1][0] = 4;
    value.xy = WorkerXY(5, 6);

    const json out = visualizer::write_json(value);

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
    EXPECT_EQ(visualizer::write_json(static_cast<KernelColor>(9)), "9");
}

// What has no serializer rule and no Interpreter fails the registry check.
static_assert(Interpretable<KernelStruct>);
static_assert(!Interpretable<KernelStructWithConstructor>);
static_assert(!Interpretable<float>);

// Every registered type, including all packet header variants, produces a DecodedElement (or ByteCounts) and serializes
// cleanly.
TEST_F(DecodeInterpretTest, EveryRegisteredTypeSerializesThroughDecodedElement) {
    const ValueContext context = make_context();
    [&]<typename... Types>(manifest::TypeList<Types...> /*types*/) {
        const auto check = [&]<typename T>(std::type_identity<T> /*type*/) {
            SCOPED_TRACE(manifest::get_manifest_type_name<T>());
            if constexpr (has_region_interpreter<T>) {
                const std::array<T, 3> elements{};
                const json out = visualizer::write_json(Interpreter<T>::interpret_region(elements, context));
                EXPECT_EQ(out.at("size_bytes"), 3);
                EXPECT_EQ(out.at("nonzero_bytes"), 0);
            } else {
                const DecodedElement element = make_decoded_element(make_zero_value<T>(), context);
                const json out = visualizer::write_json(element);
                EXPECT_FALSE(out.is_null());
            }
        };
        (check(std::type_identity<Types>{}), ...);
    }(manifest::RegisteredTypes{});
}

TEST_F(DecodeInterpretTest, DecodedRegionVariantsSerializeWithKindAndComposedReads) {
    const manifest::content::L1 single_l1{.address = 0x100, .num_elements = 1, .element_size = 4, .type = "uint32_t"};
    const manifest::content::L1 multi_l1{
        .address = 0x100,
        .num_elements = 1,
        .element_size = 4,
        .type = "uint32_t",
        .multi_sampled = manifest::MultiSampleRole::LOOP_HEARTBEAT};
    const ValueContext context = make_context();

    const RegionReads<uint32_t> reads{
        {.round = 0, .t_ns = 100, .bin_offset = 16, .elements = {11}},
        {.round = std::nullopt, .t_ns = 250, .bin_offset = 64, .elements = {42}},
    };
    const json active_json = visualizer::write_json(decode_l1_region(RegionValues<uint32_t>(reads), multi_l1, context));
    EXPECT_EQ(active_json.at("kind"), "decoded_active");
    EXPECT_EQ(active_json.at("full").at("at"), 64);
    EXPECT_EQ(active_json.at("full").at("t_ns"), 250);
    EXPECT_EQ(active_json.at("full").at("value").at("kind"), "l1_elements");
    EXPECT_EQ(active_json.at("full").at("value").at("elements"), json::array({42}));
    ASSERT_EQ(active_json.at("rounds").size(), 1u);
    EXPECT_EQ(active_json.at("rounds").at(0).at("round"), 0);
    EXPECT_EQ(active_json.at("rounds").at(0).at("read").at("at"), 16);
    EXPECT_EQ(active_json.at("rounds").at(0).at("read").at("t_ns"), 100);
    EXPECT_EQ(active_json.at("rounds").at(0).at("read").at("value").at("elements"), json::array({11}));

    const std::array<std::byte, 4> inactive_bytes{std::byte{0}, std::byte{1}, std::byte{0}, std::byte{2}};
    const json inactive_l1 = visualizer::write_json(decode_l1_region(
        RegionValues<uint32_t>(InactiveRegion(InactiveL1{.bytes = inactive_bytes, .bin_offset = 80})),
        single_l1,
        context));
    EXPECT_EQ(inactive_l1.at("kind"), "decoded_inactive_l1");
    EXPECT_EQ(inactive_l1.at("at"), 80);
    EXPECT_EQ(inactive_l1.at("bytes"), (json{{"size_bytes", 4}, {"nonzero_bytes", 2}}));

    const json unread = visualizer::write_json(
        decode_l1_region(RegionValues<uint32_t>(Unread{.code = UnreadCode::CHIP_MISSING}), single_l1, context));
    EXPECT_EQ(unread.at("kind"), "decoded_unread");
    EXPECT_EQ(unread.at("reason"), "chip_missing");
}

TEST_F(DecodeInterpretTest, StreamCountUsesRoleDetailVariant) {
    const json sender = visualizer::write_json(
        decode_stream_count(0x8005, 5, StreamRole::SENDER_FREE_SLOTS, StreamRegisterFacts{.depth = 8}));
    EXPECT_EQ(sender.at("raw"), 0x8005);
    EXPECT_EQ(sender.at("count"), 5);
    EXPECT_TRUE(sender.at("signed_count").is_null());
    EXPECT_EQ(sender.at("depth"), 8);
    EXPECT_EQ(sender.at("detail").at("kind"), "sender_free_slots_detail");
    EXPECT_EQ(sender.at("detail").at("unsent"), 3);

    const json receiver = visualizer::write_json(decode_stream_count(
        0x2,
        2,
        StreamRole::RECEIVER_PKTS_SENT,
        StreamRegisterFacts{.depth = 8, .credit_mode = CreditMode::COMPLETION}));
    EXPECT_EQ(receiver.at("detail").at("kind"), "receiver_pkts_sent_detail");
    EXPECT_EQ(receiver.at("detail").at("credit_mode"), "completion");
}

TEST_F(DecodeInterpretTest, ChipRoutingTableSerializes1dMode) {
    routing_l1_info_t table{};
    table.my_mesh_id = 0;
    table.my_device_id = 1;
    table.mesh_y_size = 1;
    table.mesh_x_size = 2;

    const json out = visualizer::write_json(decode_chip_routing_table(table, make_context()));
    EXPECT_EQ(out.at("identity").at("mesh_id"), 0);
    EXPECT_EQ(out.at("identity").at("device_id"), 1);
    EXPECT_EQ(out.at("mode").at("kind"), "routing_table1d");
}

TEST_F(DecodeInterpretTest, DecodedFileSerializesAndEmitsTypeScript) {
    const DecodedRank rank{};
    const json file = make_decoded_json(rank, facts_);
    EXPECT_EQ(file.at("header").at("file_kind"), "fabric_decoded");
    EXPECT_TRUE(file.at("field_categories").contains("router"));
    EXPECT_TRUE(file.at("field_categories").contains("sender_channel"));
    EXPECT_EQ(file.at("manifest").at("run").at("run_id"), facts_.run.run_id);
    EXPECT_TRUE(file.at("decoded").contains("findings"));
    EXPECT_TRUE(file.at("decoded").contains("chips"));
    EXPECT_TRUE(file.at("decoded").contains("routers"));

    const std::string ts = emit_decoded_ts();
    EXPECT_NE(ts.find("export interface DecodedFile {"), std::string::npos);
    EXPECT_NE(ts.find("export interface DecodedFileHeader {"), std::string::npos);
    EXPECT_NE(ts.find("export interface ManifestFacts {"), std::string::npos);
    EXPECT_NE(ts.find("export interface DecodedRankData {"), std::string::npos);
    EXPECT_NE(ts.find("export interface DecodedRouterData {"), std::string::npos);
    EXPECT_NE(ts.find("export interface ChipRoutingTable {"), std::string::npos);
    EXPECT_NE(ts.find("kind: \"packet_header_view\";"), std::string::npos);
    EXPECT_NE(ts.find("kind: \"edm_channel_worker_location_info\";"), std::string::npos);
    EXPECT_NE(ts.find("kind: \"decoded_active\";"), std::string::npos);
    EXPECT_NE(ts.find("header_slots: Record<string, HeaderSlotsAnalysis>;"), std::string::npos);
    EXPECT_EQ(ts.find(": any"), std::string::npos);
    EXPECT_EQ(ts.find(": unknown"), std::string::npos);
}

TEST_F(DecodeInterpretTest, RouterMeshIsFoundByItsRef) {
    EXPECT_EQ(&get_router_mesh(facts_, router_ref_), &facts_.meshes.at(0));
}

std::filesystem::path decoded_types_path() {
    constexpr std::string_view k_rel_path = "tt_metal/fabric/debug/visualizer/ui/js/decoded_types.d.ts";
    if (const char* home = std::getenv("TT_METAL_HOME"); home != nullptr && home[0] != '\0') {
        return std::filesystem::path(home) / k_rel_path;
    }
    std::filesystem::path root = std::filesystem::path(__FILE__).parent_path();
    for (int depth = 0; depth < 6; ++depth) {
        root = root.parent_path();
    }
    return root / k_rel_path;
}

TEST(DecodedTypesTest, GeneratedDeclarationsMatchEmitter) {
    const std::filesystem::path path = decoded_types_path();
    const std::string message =
        "Fabric decode: " + path.string() +
        " is out of date. Regenerate it with: fabric_decode --emit-ts --output " + path.string();
    ASSERT_TRUE(std::filesystem::exists(path)) << message;
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    EXPECT_EQ(text.str(), emit_decoded_ts()) << message;
}

}  // namespace
}  // namespace tt::tt_fabric::decode
