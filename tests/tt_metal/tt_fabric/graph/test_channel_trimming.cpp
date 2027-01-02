// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The trim step of the graph build: which channels a profile takes out, what it refuses, and the rows the router
// builders get. No devices.

#include "graph_test_support.hpp"

#include <unistd.h>

#include <fstream>

#include <yaml-cpp/yaml.h>

#include "tt_metal/fabric/channel_trimming_export.hpp"
#include "tt_metal/fabric/channel_trimming_io.hpp"
#include "tt_metal/fabric/graph/channel_trimming.hpp"

namespace tt::tt_fabric::graph {
namespace {

// A 2D mesh pruned to the turns routes take, and a profile captured on it with every channel used
struct Captured {
    LogicalGraph graph;
    WiringOptions options;
    TrimmingProfile profile;

    static std::optional<uint64_t> key_of(RouterIndex r) { return make_override_key(0, r); }

    std::map<RouterIndex, ChannelTrimmingOverrides> rows() const {
        return trimming_rows(graph, profile, key_of, options);
    }
    RouterIndex router(const std::string& id) const { return *graph.find_router(id); }
    CapturedSender& sender(const std::string& id, const std::string& name) {
        auto& senders = profile.routers.at(*key_of(router(id))).senders;
        return *std::find_if(senders.begin(), senders.end(), [&](const auto& s) { return s.name == name; });
    }
    ChannelTrimmingOverrides& row(const std::string& id) { return profile.rows->at(*key_of(router(id))); }
    void unused(const std::string& id, const std::string& name) {
        row(id).sender_channel_used_bitfield_by_vc &= ~(1u << sender(id, name).id);
    }
};

Captured captured_mesh(Topology topology = Topology::Mesh, bool host_rdma = false) {
    Captured c;
    c.options = routed(WiringOptions{.topology = topology});
    c.options.vc_config.requires_host_rdma = host_rdma;
    const MeshGraph mesh_graph(
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY,
        metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto").string());
    c.graph = lower_mesh_graph(mesh_graph, c.options).graph;
    c.profile.rows.emplace();
    for (RouterIndex r = 0; r < c.graph.routers.size(); ++r) {
        const auto router = captured_router(c.graph, r, c.options);
        ChannelTrimmingOverrides row;
        for (const auto& s : router.senders) {
            row.sender_channel_used_bitfield_by_vc |= 1u << s.id;
        }
        row.receiver_channel_data_forwarded_bitfield_by_vc = 1;
        row.sender_channel_forwarded_to_bitfield_by_vc[0] = 1;
        c.profile.rows->emplace(*Captured::key_of(r), row);
        c.profile.routers.emplace(*Captured::key_of(r), router);
    }
    return c;
}

std::string refusal(const Captured& c) {
    try {
        c.rows();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "accepted";
}

const std::string kInner = "m0.c9.N.p0";  // an inner chip's: the worker and, Y being routed first, one turn

TEST(FabricChannelTrimming, KeepsEverythingAProfileUses) {
    auto c = captured_mesh();
    const auto channels = c.graph.channels.size();
    const auto edges = c.graph.edges.size();
    EXPECT_THAT(trim(c.graph, c.rows(), c.options), IsEmpty());
    EXPECT_EQ(c.graph.channels.size(), channels);
    EXPECT_EQ(c.graph.edges.size(), edges);
}

TEST(FabricChannelTrimming, TakesOutExactlyTheUnusedTurn) {
    auto c = captured_mesh();
    const auto before = c.graph;
    c.unused(kInner, "vc0/fwd<S");
    EXPECT_THAT(trim(c.graph, c.rows(), c.options), ElementsAre(kInner + "/vc0/fwd<S"));
    EXPECT_EQ(c.graph.channels.size(), before.channels.size() - 1);
    // the turn into it, and its link
    EXPECT_EQ(c.graph.edges.size(), before.edges.size() - 2);
    for (RouterIndex r = 0; r < before.routers.size(); ++r) {
        auto expected = forwarding(before, before.routers[r].id);
        if (before.routers[r].id == kInner) {
            EXPECT_EQ(expected.erase("S"), 1u);
        }
        EXPECT_EQ(forwarding(c.graph, before.routers[r].id), expected) << before.routers[r].id;
    }
    // every edge still joins the channels it did
    for (const auto& e : c.graph.edges) {
        EXPECT_EQ(c.graph.channels.at(e.from).vc, c.graph.channels.at(e.to).vc);
        EXPECT_THAT(c.graph.routers[c.graph.channels[e.from].router].channels, ::testing::Contains(e.from));
        EXPECT_THAT(c.graph.routers[c.graph.channels[e.to].router].channels, ::testing::Contains(e.to));
    }
}

// The router that fed it keeps the turn on record: its kernel holds a packet for it instead of dropping it.
TEST(FabricChannelTrimming, RecordsTheTurnOnTheRouterThatFedIt) {
    auto c = captured_mesh();
    c.unused(kInner, "vc0/fwd<S");
    trim(c.graph, c.rows(), c.options);
    for (const auto& router : c.graph.routers) {
        if (router.id == "m0.c9.S.p0") {
            ASSERT_EQ(router.trimmed_turns.size(), 1u);
            EXPECT_EQ(router.trimmed_turns[0].vc, 0u);
            EXPECT_EQ(*router.trimmed_turns[0].to, RoutingDirection::N);
        } else {
            EXPECT_THAT(router.trimmed_turns, IsEmpty()) << router.id;
        }
    }
}

TEST(FabricChannelTrimming, KeepsWorkersHostRdmaAndReceivers) {
    auto c = captured_mesh(Topology::Mesh, /*host_rdma=*/true);
    for (auto& [key, row] : *c.profile.rows) {
        row = {};
    }
    trim(c.graph, c.rows(), c.options);
    for (RouterIndex r = 0; r < c.graph.routers.size(); ++r) {
        const auto senders = c.graph.channels_of(r, ChannelKind::Sender);
        ASSERT_EQ(senders.size(), 2u) << c.graph.routers[r].id;
        EXPECT_TRUE(c.graph.channels[senders[0]].injection && c.graph.channels[senders[1]].injection);
        EXPECT_EQ(c.graph.channels_of(r, ChannelKind::Receiver).size(), 1u);
    }
}

TEST(FabricChannelTrimming, ARouterWithoutARowKeepsItsChannels) {
    auto c = captured_mesh();
    c.unused(kInner, "vc0/fwd<S");
    c.profile.rows->erase(*Captured::key_of(c.router(kInner)));
    const auto rows = c.rows();
    EXPECT_FALSE(rows.contains(c.router(kInner)));
    EXPECT_THAT(trim(c.graph, rows, c.options), IsEmpty());
}

TEST(FabricChannelTrimming, AnOverrideReplacesTheProfile) {
    auto c = captured_mesh();
    c.unused(kInner, "vc0/fwd<S");
    c.profile.overrides.per_vc[0].force_enable_all_sender_channels = true;
    EXPECT_THAT(trim(c.graph, c.rows(), c.options), IsEmpty());
    // its indices are stock's positions, on every router and without a profile: here the worker and the third producer
    c.profile.rows.reset();
    c.profile.routers.clear();
    c.profile.overrides.per_vc[0] = {.force_enable_sender_channels = std::vector<size_t>{0, 3}};
    trim(c.graph, c.rows(), c.options);
    EXPECT_THAT(forwarding(c.graph, kInner), ElementsAre("S"));
    EXPECT_THAT(forwarding(c.graph, "m0.c9.S.p0"), ElementsAre("N"));
    EXPECT_THAT(forwarding(c.graph, "m0.c9.E.p0"), ElementsAre("S"));
}

TEST(FabricChannelTrimming, RefusesAProfileOfAnotherFabric) {
    const auto good = captured_mesh();
    ASSERT_EQ(refusal(good), "accepted");

    auto c = good;
    c.profile.routers.erase(*Captured::key_of(c.router(kInner)));
    EXPECT_THAT(refusal(c), ::testing::AllOf(HasSubstr(kInner), HasSubstr("doesn't name")));

    c = good;
    c.profile.routers.at(*Captured::key_of(c.router(kInner))).router = "m0.c9.N.p1";
    EXPECT_THAT(refusal(c), ::testing::AllOf(HasSubstr(kInner), HasSubstr("captured on router m0.c9.N.p1")));

    c = good;
    c.sender(kInner, "vc0/fwd<S").name = "vc0/fwd<Z";
    EXPECT_THAT(refusal(c), ::testing::AllOf(HasSubstr(kInner), HasSubstr("vc0/fwd<S"), HasSubstr("doesn't list")));

    c = good;
    c.sender(kInner, "vc0/fwd<S").id = 7;
    EXPECT_THAT(refusal(c), ::testing::AllOf(HasSubstr(kInner), HasSubstr("vc0/fwd<S"), HasSubstr("as id 7")));

    // a turn pruning left out: fine where the capture has it unused, another routing where it was used
    c = good;
    c.profile.routers.at(*Captured::key_of(c.router(kInner))).senders.push_back({.name = "vc0/fwd<Z", .id = 8});
    EXPECT_EQ(refusal(c), "accepted");
    c.row(kInner).sender_channel_used_bitfield_by_vc |= 1u << 8;
    EXPECT_THAT(refusal(c), ::testing::AllOf(HasSubstr(kInner), HasSubstr("vc0/fwd<Z"), HasSubstr("no route")));

    c = good;
    c.profile.rows->emplace(make_override_key(1, 0), ChannelTrimmingOverrides{});
    EXPECT_THAT(refusal(c), HasSubstr("1 of its"));
}

// The router's own numbers: what survives, moved up, with its packet sizes.
TEST(FabricChannelTrimming, RowsMoveToTheRoutersOwnNumbers) {
    const CapturedRouter router{
        .router = kInner,
        .senders = {
            {.name = "vc0/worker", .id = 0, .channel = 0},
            {.name = "vc0/fwd<S", .id = 3, .channel = 1},
            {.name = "vc1/fwd<S", .id = 6, .channel = 2}}};
    ChannelTrimmingOverrides row;
    row.sender_channel_used_bitfield_by_vc = (1u << 3) | (1u << 5) | (1u << 6);
    row.sender_channel_max_packet_size_seen_bytes_by_vc[3] = 4096;
    row.sender_channel_max_packet_size_seen_bytes_by_vc[6] = 128;
    row.receiver_channel_data_forwarded_bitfield_by_vc = 0b01;

    auto own = in_own_channels(row, router, {0});
    EXPECT_EQ(own.sender_channel_used_bitfield_by_vc, 0b110);
    EXPECT_EQ(own.sender_channel_max_packet_size_seen_bytes_by_vc[1], 4096);
    EXPECT_EQ(own.sender_channel_max_packet_size_seen_bytes_by_vc[2], 128);
    EXPECT_EQ(own.receiver_channel_data_forwarded_bitfield_by_vc, 0b01);
    EXPECT_EQ(own.sender_channel_forwarded_to_bitfield_by_vc[0], 0);

    // a receiver with a turn left is kept, as one that forwards: its downstream waits for it to connect
    own = in_own_channels(row, router, {0, 1});
    EXPECT_EQ(own.receiver_channel_data_forwarded_bitfield_by_vc, 0b11);
    EXPECT_NE(own.sender_channel_forwarded_to_bitfield_by_vc[1], 0);
}

// What a router records of its forwards is the downstream channel's id in the file, not its place on a router that
// sizes its own channels.
TEST(FabricChannelTrimming, ForwardsAreRecordedByTheFilesIds) {
    const uint64_t key = make_override_key(0, 4);
    const CapturedRouterMap routers{
        {key,
         {.router = kInner,
          .senders = {{.name = "vc0/worker", .id = 0, .channel = 0}, {.name = "vc0/fwd<S", .id = 3, .channel = 1}}}}};
    EXPECT_EQ(captured_sender_id(routers, key, 0), 0u);
    EXPECT_EQ(captured_sender_id(routers, key, 1), 3u);
    EXPECT_ANY_THROW(captured_sender_id(routers, key, 2));
    EXPECT_EQ(captured_sender_id({}, key, 1), 1u) << "a stock-sized fabric: its channels are the ids";
}

// One sender left by trimming says nothing about the receiver, and the speedy path would stop it forwarding.
TEST(FabricChannelTrimming, OneSenderLeftIsNoReasonToStopForwarding) {
    ChannelTrimmingOverrides row;
    row.sender_channel_used_bitfield_by_vc = 1;
    row.receiver_channel_data_forwarded_bitfield_by_vc = 1;
    row.sender_channel_forwarded_to_bitfield_by_vc[0] = 1;
    const auto forwards = try_derive_vc0_trim_fast_path_info(row, 1, {});
    ASSERT_TRUE(vc0_speedy_path_enabled(1, false, *forwards));
    EXPECT_FALSE(vc0_receiver_can_be_speedy(forwards, 1));
    EXPECT_TRUE(vc0_receiver_can_be_speedy(forwards, 0));
    row.sender_channel_forwarded_to_bitfield_by_vc[0] = 0;
    EXPECT_TRUE(vc0_receiver_can_be_speedy(try_derive_vc0_trim_fast_path_info(row, 1, {}), 1));
    EXPECT_FALSE(vc0_receiver_can_be_speedy(std::nullopt, 1));
}

// What a router wrote in its own numbers comes back from the file under stock's ids, with its names.
TEST(FabricChannelTrimming, ACaptureSurvivesTheFile) {
    const CapturedRouter router{
        .router = kInner,
        .senders = {
            {.name = "vc0/worker", .id = 0, .channel = 0},
            {.name = "vc0/fwd<S", .id = 3, .channel = 1},
            {.name = "vc1/fwd<S", .id = 6, .channel = 2}}};
    ChannelTrimmingOverrides own;
    own.sender_channel_used_bitfield_by_vc = 0b110;
    own.sender_channel_max_packet_size_seen_bytes_by_vc[1] = 4096;
    own.receiver_channel_data_forwarded_bitfield_by_vc = 1;

    YAML::Emitter out;
    out << YAML::BeginMap << YAML::Key << "channel_trimming_capture" << YAML::Value << YAML::BeginMap;
    out << YAML::Key << "chip_4" << YAML::Value << YAML::BeginMap;
    out << YAML::Key << "eth_channel_2" << YAML::Value << YAML::BeginMap;
    emit_captured_router(out, own, router, "NORTH");
    out << YAML::EndMap << YAML::EndMap << YAML::EndMap << YAML::EndMap;
    const auto path = std::filesystem::path(::testing::TempDir()) / fmt::format("trimming_{}.yaml", ::getpid());
    std::ofstream(path) << out.c_str();

    const auto rows = load_channel_trimming_overrides(path.string());
    const auto routers = load_captured_routers(path.string());
    std::filesystem::remove(path);
    const auto key = make_override_key(4, 2);
    EXPECT_EQ(rows.at(key).sender_channel_used_bitfield_by_vc, (1u << 3) | (1u << 6));
    EXPECT_EQ(rows.at(key).sender_channel_max_packet_size_seen_bytes_by_vc[3], 4096);
    EXPECT_TRUE(rows.at(key).is_receiver_channel_data_forwarded(0));
    EXPECT_EQ(rows.at(key), in_stock_ids(own, router));
    ASSERT_EQ(routers.at(key).senders.size(), 3u);
    EXPECT_EQ(routers.at(key).router, kInner);
    EXPECT_EQ(routers.at(key).senders[1].name, "vc0/fwd<S");
    EXPECT_EQ(routers.at(key).senders[1].id, 3u);
}

}  // namespace
}  // namespace tt::tt_fabric::graph
