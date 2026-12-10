// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// validate_manifest: the hand-built facts keep every rule, and each rule flags a mutation that breaks it, at the
// mutated part's path.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_validate.hpp"

#include "../support/manifest_checks.hpp"
#include "../support/manifest_test_facts.hpp"

namespace tt::tt_fabric::manifest {
namespace {

const std::string k_e0 = "/meshes/M0/chips/C0/local/routers/E0";

// validate_manifest flags `facts` at `path`, with a message holding `message`.
void expect_violation(const ManifestFacts& facts, const std::string& path, std::string_view message) {
    const auto violations = validate_manifest(facts);
    const bool found = std::ranges::any_of(violations, [&](const ManifestViolation& violation) {
        return violation.path == path && violation.message.find(message) != std::string::npos;
    });
    std::string all;
    for (const auto& violation : violations) {
        all += "\n  " + violation.path + ": " + violation.message;
    }
    EXPECT_TRUE(found) << "expected " << path << " with \"" << message << "\", got:" << all;
}

Router& get_e0(ManifestFacts& facts) { return get_router(facts, "M0/C0/E0"); }

TEST(ManifestValidators, MinimalFactsAreValid) { expect_valid(make_facts()); }

TEST(ManifestValidators, EveryPartIsValid) { expect_valid(make_facts_with_every_part()); }

// ============ References resolve ============

TEST(ManifestValidators, FlagsAPeerItCannotResolve) {
    auto no_router = make_facts();
    get_e0(no_router).link.peer =
        RouterRef{.node = FabricNodeId(MeshId{0}, 0), .key = {.direction = eth_chan_directions::NORTH}};
    expect_violation(no_router, k_e0 + "/link/peer", "a router its chip doesn't have");

    auto no_chip = make_facts();
    get_e0(no_chip).link.peer =
        RouterRef{.node = FabricNodeId(MeshId{5}, 0), .key = {.direction = eth_chan_directions::WEST}};
    expect_violation(no_chip, k_e0 + "/link/peer", "a chip this manifest doesn't have");
}

const FabricNodeId k_c0{MeshId{0}, 0};

TEST(ManifestValidators, FlagsARouterProducerThatIsNotASibling) {
    const std::string producer = k_e0 + "/channels/senders/vc0/ch0/producer/router";
    const auto produced_by = [](const RouterRef& router) {
        auto facts = make_facts_with_every_part();
        get_e0(facts).channels.senders.at(0).at(0).producer = SiblingRouter{.router = router};
        return facts;
    };

    expect_violation(
        produced_by({.node = k_c0, .key = {.direction = eth_chan_directions::NORTH}}),
        producer,
        "a router this chip doesn't have");
    // Producer is a router on another chip
    expect_violation(
        produced_by({.node = FabricNodeId(MeshId{0}, 1), .key = {.direction = eth_chan_directions::Z}}),
        producer,
        "not a sibling");
    // Producer is a router on a different routing plane
    expect_violation(
        produced_by({.node = k_c0, .key = {.direction = eth_chan_directions::Z, .routing_plane = 1}}),
        producer,
        "not a sibling");
    // Producer is a router in the same direction (same router, which cannot be its own producer)
    expect_violation(
        produced_by({.node = k_c0, .key = {.direction = eth_chan_directions::EAST}}), producer, "not a sibling");
}

TEST(ManifestValidators, FlagsAnEdgeLandingItCannotResolve) {
    const std::string landing = k_e0 + "/intra_chip_downstream_edges/vc0/edge1/downstream_channel";
    const auto landing_on = [](const SenderChannelRef& channel) {
        auto facts = make_facts_with_every_part();
        get_e0(facts).intra_chip_downstream_edges.at(0).at(0).downstream_channel = channel;
        return facts;
    };
    const RouterRef z0{.node = k_c0, .key = {.direction = eth_chan_directions::Z}};
    expect_violation(
        landing_on({.router = {.node = k_c0, .key = {.direction = eth_chan_directions::NORTH}}}),
        landing,
        "a router this chip doesn't have");
    expect_violation(
        landing_on({.router = {.node = FabricNodeId(MeshId{0}, 1), .key = z0.key}}), landing, "not a sibling's");
    expect_violation(
        landing_on({.router = {.node = k_c0, .key = {.direction = eth_chan_directions::Z, .routing_plane = 1}}}),
        landing,
        "not a sibling's");
    expect_violation(landing_on({.router = z0, .vc = 1}), landing, "on another VC than the edge's, vc0");
    expect_violation(landing_on({.router = z0, .channel = 5}), landing, "a sender channel its router doesn't have");
}

TEST(ManifestValidators, FlagsALocalSyncItCannotResolve) {
    auto remote_master = make_facts();
    get_local_chip(remote_master, "M0/C0").local_sync->master =
        RouterRef{.node = FabricNodeId(MeshId{0}, 1), .key = {.direction = eth_chan_directions::WEST}};
    expect_violation(remote_master, "/meshes/M0/chips/C0/local/local_sync/master", "not a router on this chip");

    auto missing = make_facts();
    get_local_chip(missing, "M0/C0").local_sync.reset();
    expect_violation(missing, "/meshes/M0/chips/C0/local/local_sync", "is null, but the chip has routers");
}

TEST(ManifestValidators, FlagsAToSenderCounterArrayShorterThanTheSenderChannels) {
    auto facts = make_facts_with_every_part();
    auto& counters = get_router(facts, "M0/C0/Z0").credit_counters;
    counters.get(CreditCounterArray::TO_SENDER_COMPLETION).num_elements = 1;
    expect_violation(
        facts,
        "/meshes/M0/chips/C0/local/routers/Z0/credit_counters/to_sender_completion/num_elements",
        "the router has 2 sender channels");
}

TEST(ManifestValidators, FlagsAPhysicalEriscWithNoResetMask) {
    auto facts = make_facts();
    get_e0(facts).eriscs.at(0).physical_erisc = 1;
    expect_violation(facts, k_e0 + "/eriscs/erisc0/physical_erisc", "soft_reset has 1 reset masks");
}

TEST(ManifestValidators, FlagsAChannelServicedByAnEriscTheRouterDoesNotHave) {
    auto facts = make_facts();
    get_e0(facts).channels.receivers.at(0).at(0).serviced_by_eriscs = {1};
    expect_violation(facts, k_e0 + "/channels/receivers/vc0/ch0/serviced_by_eriscs", "names ERISC 1");
}

// ============ Lists line up ============

// Every per-ERISC list under a router has one entry per ERISC.
TEST(ManifestValidators, FlagsAPerEriscListThatIsNotOnePerErisc) {
    auto fields = make_facts();
    get_e0(fields).fields.emplace_back();
    expect_violation(fields, k_e0 + "/fields", "has 2 entries, one per ERISC, but the router has 1 ERISCs");

    auto sender_fields = make_facts();
    get_e0(sender_fields).channels.senders.at(0).at(0).fields.clear();
    expect_violation(sender_fields, k_e0 + "/channels/senders/vc0/ch0/fields", "has 0 entries, one per ERISC");

    auto forwards_on = make_facts();
    get_e0(forwards_on).channels.receivers.at(0).at(0).forwards_on_vc.clear();
    expect_violation(forwards_on, k_e0 + "/channels/receivers/vc0/ch0/forwards_on_vc", "has 0 entries, one per ERISC");

    auto peer_slots = make_facts();
    get_e0(peer_slots).channels.receivers.at(0).at(0).peer_receiver_slots.clear();
    expect_violation(
        peer_slots, k_e0 + "/channels/receivers/vc0/ch0/peer_receiver_slots", "has 0 entries, one per ERISC");

    auto edge_fields = make_facts_with_every_part();
    get_e0(edge_fields).intra_chip_downstream_edges.at(0).at(0).fields.clear();
    expect_violation(
        edge_fields, k_e0 + "/intra_chip_downstream_edges/vc0/edge1/fields", "has 0 entries, one per ERISC");
}

// Every per-VC list under a router has one entry per VC: as many as its sender channels' list.
TEST(ManifestValidators, FlagsAPerVcListThatIsNotOnePerVc) {
    auto receivers = make_facts();
    get_e0(receivers).channels.receivers.emplace_back();
    expect_violation(receivers, k_e0 + "/channels/receivers", "has 2 VCs, but the router has 1");

    auto edges = make_facts();
    get_e0(edges).intra_chip_downstream_edges.clear();
    expect_violation(edges, k_e0 + "/intra_chip_downstream_edges", "has 0 VCs, but the router has 1");
}

TEST(ManifestValidators, FlagsAVcWithSendersButNoCreditTransport) {
    auto facts = make_facts_with_every_part();
    facts.meshes.at(0).credit_transport->pop_back();
    expect_violation(facts, "/meshes/M0/credit_transport", "no entry for vc1");
}

TEST(ManifestValidators, FlagsCreditTransportVcsOutOfOrderOrPastTheLast) {
    auto order = make_facts_with_every_part();
    std::ranges::reverse(*order.meshes.at(0).credit_transport);
    expect_violation(order, "/meshes/M0/credit_transport/vc0", "is out of order: VCs rise");

    auto range = make_facts_with_every_part();
    range.meshes.at(0).credit_transport->at(1).vc = builder_config::MAX_NUM_VCS;
    expect_violation(range, "/meshes/M0/credit_transport/vc3", "is not a VC: VCs are below 3");
}

// ============ Type names are registered ============

TEST(ManifestValidators, FlagsATypeThisBuildDoesNotRegister) {
    auto packet_header = make_facts();
    packet_header.fabric.packet_header = "NotAType";
    expect_violation(packet_header, "/fabric/packet_header", "a type this build doesn't register");
}

// ============ Derived values follow their definitions ============

TEST(ManifestValidators, FlagsAnInactiveMultiSampledRegionOrRegister) {
    auto region = make_facts_with_every_part();
    get_e0(region).leftover_l1->multi_sampled = MultiSampleRole::LOOP_HEARTBEAT;
    expect_violation(region, k_e0 + "/leftover_l1/active", "the region is multi_sampled");

    auto stream = make_facts_with_every_part();
    get_e0(stream).fields.at(0).erisc_sync->active = false;
    expect_violation(stream, k_e0 + "/fields/erisc0/erisc_sync/active", "the register is multi_sampled");
}

// A 2D router's live downstreams hold real directions on each VC, in enum order, each once.
TEST(ManifestValidators, FlagsLiveDownstreamsThatAreNotDirectionsInOrder) {
    auto facts = make_facts_with_every_part();
    get_e0(facts).live_downstreams->get(DownstreamArrayVc::VC1) = {
        eth_chan_directions::NORTH, eth_chan_directions::EAST, eth_chan_directions::COUNT};
    expect_violation(facts, k_e0 + "/live_downstreams/vc1/1", "is out of order: directions rise in enum order");
    expect_violation(facts, k_e0 + "/live_downstreams/vc1/2", "is count, which is not a direction");
}

TEST(ManifestValidators, FlagsAReceiverWhoseEriscsForwardOnDifferentVcs) {
    auto facts = make_facts_with_every_part();
    // E0's VC0 receiver, run by both ERISCs: the second is fed no forwarding VC, though the first forwards on VC0.
    ReceiverChannel& receiver = get_e0(facts).channels.receivers.at(0).at(0);
    receiver.serviced_by_eriscs = {0, 1};
    receiver.fields.at(1).intermesh_ingress = receiver.fields.at(0).intermesh_ingress;
    expect_violation(
        facts, k_e0 + "/channels/receivers/vc0/ch0/forwards_on_vc/erisc1", "is null, but erisc0's is 0");
}

TEST(ManifestValidators, FlagsAReceiverWhoseEriscsDisagreeOnIntermeshIngress) {
    auto facts = make_facts_with_every_part();
    ReceiverChannel& receiver = get_e0(facts).channels.receivers.at(0).at(0);
    receiver.serviced_by_eriscs = {0, 1};
    receiver.forwards_on_vc.at(1) = receiver.forwards_on_vc.at(0);
    receiver.fields.at(1).intermesh_ingress = true;
    expect_violation(
        facts, k_e0 + "/channels/receivers/vc0/ch0/fields/erisc1/intermesh_ingress", "is true, but erisc0's is false");
}

TEST(ManifestValidators, FlagsTwoRoutersOnAPlaneFacingTheSameWay) {
    auto facts = make_facts_with_every_part();
    // Z0 says it faces east, as E0 does.
    get_router(facts, "M0/C0/Z0").fields.at(0).my_direction = eth_chan_directions::EAST;
    expect_violation(
        facts, "/meshes/M0/chips/C0/local/routers/Z0/fields/erisc0/my_direction", "is east, as M0/C0/E0's is");
}

TEST(ManifestValidators, FlagsAnExpressAxisWithoutExpressRouting) {
    auto facts = make_facts_with_every_part();
    facts.meshes.at(1).express_axis.reset();
    expect_violation(facts, "/meshes/M1/express_axis", "null exactly when express_routing is false");
}

TEST(ManifestValidators, FlagsDuplicateIdsAndKeys) {
    auto dup_mesh = make_facts();
    dup_mesh.meshes.push_back(dup_mesh.meshes.at(0));
    expect_violation(dup_mesh, "/meshes/M0", "duplicates mesh 0");

    auto dup_chip = make_facts();
    dup_chip.meshes.at(0).chips.push_back(dup_chip.meshes.at(0).chips.at(1));
    expect_violation(dup_chip, "/meshes/M0/chips/C1", "duplicates chip 1");

    auto dup_router = make_facts();
    get_local_chip(dup_router, "M0/C0").routers.push_back(get_e0(dup_router));
    expect_violation(dup_router, k_e0, "duplicates router E0");

    auto dup_edge = make_facts_with_every_part();
    auto& edges = get_e0(dup_edge).intra_chip_downstream_edges.at(0);
    edges.push_back(edges.at(0));
    expect_violation(dup_edge, k_e0 + "/intra_chip_downstream_edges/vc0/edge1", "duplicates edge 1");
}

// ============ Host clears ============

TEST(ManifestValidators, FlagsAHostClearThatStartsNoRegion) {
    auto facts = make_facts();
    facts.fabric.host_clears.at(0).address = 0x500;
    expect_violation(facts, "/fabric/host_clears/0", "starts at 0x500, where M0/C0/E0 has no region");
}

}  // namespace
}  // namespace tt::tt_fabric::manifest
