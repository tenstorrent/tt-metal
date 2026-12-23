// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Verifies requirement-driven stream-register placement, budget enforcement, pinned-id exclusivity,
// deterministic layout, the kernel's 38-name CT-arg set, and inactive-consumer sentinels. The
// {express, VC1 absent} case requires 20 of 32 registers.

#include <gtest/gtest.h>

#include <hostdevcommon/fabric_common.h>

#include <map>
#include <set>
#include <string>

#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"

namespace tt::tt_fabric {
namespace {

// The placement inputs are the fabric's family maxima; single-family fabrics keep their own count.
StreamPlacementInputs legacy_2d_placement() {
    return StreamPlacementInputs{
        .max_sender_counts = {4, 3, 0},
        .max_receiver_counts = {1, 1, 0},
        .vc2_present = false,
        .tensix_relay_present = false};
}

// A legacy fabric with an intermesh boundary: the boundary family's five-wide VC0 is the fabric max.
StreamPlacementInputs legacy_with_boundary_placement() {
    return StreamPlacementInputs{
        .max_sender_counts = {5, 4, 0},
        .max_receiver_counts = {1, 1, 0},
        .vc2_present = false,
        .tensix_relay_present = false};
}

StreamPlacementInputs express_full_placement() {
    return StreamPlacementInputs{
        .max_sender_counts = {5, 4, 1},
        .max_receiver_counts = {1, 1, 1},
        .vc2_present = true,
        .tensix_relay_present = false};
}

// The shape a 2D mesh with VC2 and no intermesh actually builds: VC2 present, VC1 entirely absent.
StreamPlacementInputs vc2_without_vc1_placement() {
    return StreamPlacementInputs{
        .max_sender_counts = {4, 0, 1},
        .max_receiver_counts = {1, 0, 1},
        .vc2_present = true,
        .tensix_relay_present = false};
}

StreamPlacementInputs express_vc1_absent_placement() {
    return StreamPlacementInputs{
        .max_sender_counts = {5, 0, 0},
        .max_receiver_counts = {1, 0, 0},
        .vc2_present = false,
        .tensix_relay_present = false};
}

std::set<std::string> emitted_names(const StreamAssignment& a) {
    std::set<std::string> names;
    for (const auto& [name, value] : a.named_args()) {
        names.insert(name);
    }
    return names;
}

TEST(StreamAssignmentTest, Legacy2DFitsAndPlacesDeterministically) {
    const auto a = make_stream_assignment(stream_requirements(legacy_2d_placement(), CreditTransportPlan{}));
    // The layout: the vc0 sender-free-slots base pinned at the worker-facing constant (the bottom
    // of the file), then one contiguous run (receivers, acked, completed, downstream, vc1
    // sender-free).
    // The worker-facing contract, read from the header worker-space and ControlPlane already read:
    EXPECT_EQ(a.id(StreamRole::SENDER_FREE_SLOTS, 0, 0), connection_interface::sender_channel_0_free_slots_stream_id);
    EXPECT_EQ(a.id(StreamRole::SENDER_FREE_SLOTS, 0, 3), 3u);
    EXPECT_EQ(a.id(StreamRole::RECEIVER_PKTS_SENT, 0, 0), 4u);
    EXPECT_EQ(a.id(StreamRole::RECEIVER_PKTS_SENT, 1, 0), 5u);
    EXPECT_EQ(a.id(StreamRole::SENDER_PKTS_ACKED, 0, 0), 6u);
    EXPECT_EQ(a.id(StreamRole::SENDER_PKTS_ACKED, 0, 3), 9u);
    EXPECT_EQ(a.id(StreamRole::SENDER_PKTS_COMPLETED, 0, 0), 10u);
    EXPECT_EQ(a.id(StreamRole::SENDER_PKTS_COMPLETED, 1, 0), 14u);
    EXPECT_EQ(a.id(StreamRole::SENDER_PKTS_COMPLETED, 1, 2), 16u);
    EXPECT_EQ(a.id(StreamRole::DOWNSTREAM_FREE_SLOTS, 0, 0), 17u);
    EXPECT_EQ(a.id(StreamRole::DOWNSTREAM_FREE_SLOTS, 1, 3), 24u);
    EXPECT_EQ(a.id(StreamRole::SENDER_FREE_SLOTS, 1, 2), 27u);
    // A four-wide VC0 has no fifth ack.
    EXPECT_FALSE(a.has(StreamRole::SENDER_PKTS_ACKED, 0, 4));
}

TEST(StreamAssignmentTest, ExpressFullFitsWithVc1OnCounters) {
    CreditTransportPlan plan{};
    plan.vc1_uses_counters = true;
    plan.vc2_uses_counters = true;
    const auto a = make_stream_assignment(stream_requirements(express_full_placement(), plan));
    // 3 receivers (VC1 and VC2 both have one, so VC2's lands on channel 2) + 5 acked + 5 completed
    // + 8 downstream + 9 sender-free = 30, exactly filling the region below the pinned pair, with
    // the VC2 sender/receiver live on their pinned ids. No margin left here.
    EXPECT_EQ(a.id(StreamRole::RECEIVER_PKTS_SENT, 2, 0), 7u);
    EXPECT_EQ(a.id(StreamRole::SENDER_FREE_SLOTS, 1, 3), 29u);
    EXPECT_FALSE(a.has(StreamRole::SENDER_PKTS_COMPLETED, 1, 0));
    EXPECT_FALSE(a.has(StreamRole::SENDER_PKTS_ACKED, 1, 0));
}

TEST(StreamAssignmentTest, Vc2ReceiverTakesChannelOneWhenVc1IsAbsent) {
    // Receiver roles use dense channel indices: when VC1 is absent, VC2 occupies channel 1.
    CreditTransportPlan plan{};
    plan.vc2_uses_counters = true;
    const auto a = make_stream_assignment(stream_requirements(vc2_without_vc1_placement(), plan));
    EXPECT_TRUE(a.has(StreamRole::RECEIVER_PKTS_SENT, 1, 0));
    EXPECT_LT(a.id(StreamRole::RECEIVER_PKTS_SENT, 1, 0), k_unused_stream_id);
    // Channel 2 stays empty: only VC0 and VC2 have receivers, so they occupy channels 0 and 1.
    EXPECT_FALSE(a.has(StreamRole::RECEIVER_PKTS_SENT, 2, 0));
}

TEST(StreamAssignmentTest, Vc2ForwardingGetsSendersAndDownstreams) {
    auto placement = vc2_without_vc1_placement();
    placement.max_sender_counts[2] = 4;
    placement.vc2_forwards = true;
    CreditTransportPlan plan;
    plan.vc0_uses_counters = plan.vc1_uses_counters = plan.vc2_uses_counters = true;
    const auto a = make_stream_assignment(stream_requirements(placement, plan));
    std::map<std::string, uint32_t> args;
    for (const auto& [name, value] : a.named_args()) {
        args[name] = value;
    }
    EXPECT_EQ(a.sender_free_slots(2, 0), StreamRegAssignments::IncrementOnWrite::vc2_sender_free_slots_stream_id);
    std::set<uint32_t> ids;
    for (uint32_t ch = 1; ch < 4; ++ch) {
        const uint32_t id = a.sender_free_slots(2, ch);
        EXPECT_LT(id, StreamRegAssignments::num_eth_stream_registers);
        ids.insert(id);
    }
    for (uint32_t edge = 1; edge <= 4; ++edge) {
        const uint32_t id = args.at("VC2_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_" + std::to_string(edge) + "_STREAM_ID");
        EXPECT_LT(id, StreamRegAssignments::num_eth_stream_registers);
        ids.insert(id);
    }
    EXPECT_EQ(ids.size(), 7u);

    const auto plain = make_stream_assignment(stream_requirements(vc2_without_vc1_placement(), plan));
    EXPECT_FALSE(emitted_names(plain).contains("VC2_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_1_STREAM_ID"));
}

// A domain with VC1 (several meshes) and one without count VC2 arrivals on different registers, so the fingerprint two
// domains compare before connecting covers that register (inter_domain.cpp).
TEST(StreamAssignmentTest, Vc2ReceiverRegisterDependsOnVc1) {
    const auto vc2_register = [](bool has_vc1) {
        const CreditTransportPlan plan{.vc0_uses_counters = true, .vc1_uses_counters = true, .vc2_uses_counters = true};
        const StreamPlacementInputs placement{
            .max_sender_counts = {6, has_vc1 ? 4u : 0u, 4},
            .max_receiver_counts = {1, has_vc1 ? 1u : 0u, 1},
            .vc2_present = true,
            .tensix_relay_present = false,
            .vc2_forwards = true};
        const auto channel = receiver_channels_by_vc({true, has_vc1, true})[2].value();
        return make_stream_assignment(stream_requirements(placement, plan)).receiver_packets_received(channel);
    };
    EXPECT_LT(vc2_register(true), StreamRegAssignments::num_eth_stream_registers);
    EXPECT_LT(vc2_register(false), StreamRegAssignments::num_eth_stream_registers);
    EXPECT_NE(vc2_register(true), vc2_register(false));
}

// Where each router sizes its own channels, a router whose four VC2 senders all forward gets four ids for them, and
// register 30 is only a VC2 worker's. The stock table has one fewer, at the same ids.
TEST(StreamAssignmentTest, Vc2ForwardingByRoleGetsOneIdPerRank) {
    CreditTransportPlan plan;
    plan.vc0_uses_counters = plan.vc1_uses_counters = plan.vc2_uses_counters = true;
    for (const uint32_t vc1 : {0u, 4u}) {
        SCOPED_TRACE("vc1 senders " + std::to_string(vc1));
        StreamPlacementInputs placement{
            .max_sender_counts = {6, vc1, 4},
            .max_receiver_counts = {1, vc1 != 0 ? 1u : 0u, 1},
            .vc2_present = true,
            .tensix_relay_present = false,
            .vc2_forwards = true};
        const auto stock_need = stream_requirements(placement, plan);
        const auto stock = make_stream_assignment(stock_need);
        placement.vc2_forwarding_by_role = true;
        const auto by_role_need = stream_requirements(placement, plan);
        const auto by_role = make_stream_assignment(by_role_need);

        auto total = [](const StreamRequirements& need) {
            uint32_t n = 0;
            for (const auto& g : need.groups) {
                n += g.count;
            }
            return n;
        };
        EXPECT_EQ(total(stock_need), vc1 == 0 ? 19u : 28u);
        EXPECT_EQ(total(by_role_need), vc1 == 0 ? 20u : 29u);

        std::set<uint32_t> forwarding;
        for (uint32_t rank = 0; rank < 4; ++rank) {
            ASSERT_TRUE(by_role.has(StreamRole::SENDER_FREE_SLOTS, 2, rank));
            const uint32_t id = by_role.id(StreamRole::SENDER_FREE_SLOTS, 2, rank);
            EXPECT_LT(id, StreamRegAssignments::IncrementOnWrite::vc2_sender_free_slots_stream_id);
            forwarding.insert(id);
        }
        EXPECT_EQ(forwarding.size(), 4u);
        const uint32_t first = vc1 == 0 ? 16u : 25u;  // where the stock table has them
        EXPECT_EQ(forwarding, (std::set<uint32_t>{first, first + 1, first + 2, first + 3}));

        // Stock: three forwarding ids, and no fourth.
        for (uint32_t rank = 0; rank < 3; ++rank) {
            EXPECT_EQ(stock.id(StreamRole::SENDER_FREE_SLOTS, 2, rank), first + rank);
        }
        EXPECT_FALSE(stock.has(StreamRole::SENDER_FREE_SLOTS, 2, 3));
    }
}

TEST(StreamAssignmentTest, ExpressFullWithVc1OnRegistersOverruns) {
    // Maximal express with VC1 on registers needs 33 registers, exceeding the 30 below the pinned
    // pair. VC2 stays on counters so this isolates the register budget.
    CreditTransportPlan plan{};
    plan.vc2_uses_counters = true;
    EXPECT_ANY_THROW(make_stream_assignment(stream_requirements(express_full_placement(), plan)));
}

TEST(StreamAssignmentTest, Vc2OnRegistersIsRefused) {
    // VC2's sender is flat position 9, one past the completed table's declared extent, so it has no
    // completion register. A plan that puts it on registers must fail here rather than silently
    // handing its sender a sentinel to poll while the receiver acks through counters.
    EXPECT_ANY_THROW(stream_requirements(express_full_placement(), CreditTransportPlan{}));
}

TEST(StreamAssignmentTest, BoundaryOnRegistersStatesFullNeedAndHitsTheBudgetWall) {
    // A 5/4 boundary fabric with both VCs on registers needs 33: 2 receivers + 5 acked + 9 completed
    // + 8 downstream + 9 sender-free. This exceeds both the 30 below the pinned pair and all 32
    // registers, so register-based credits cannot serve this shape.
    EXPECT_ANY_THROW(
        make_stream_assignment(stream_requirements(legacy_with_boundary_placement(), CreditTransportPlan{})));
}

TEST(StreamAssignmentTest, ExpressVc1AbsentFits) {
    CreditTransportPlan plan{};
    plan.vc1_uses_counters = true;

    // VC1 is absent, so the need is 1 receiver + 5 acked + 5 completed + 4 downstream + 5
    // sender-free = 20 registers.
    const auto a = make_stream_assignment(stream_requirements(express_vc1_absent_placement(), plan));
    EXPECT_EQ(a.id(StreamRole::SENDER_PKTS_ACKED, 0, 4), 10u);  // the fifth ack exists
    EXPECT_EQ(a.id(StreamRole::SENDER_PKTS_COMPLETED, 0, 4), 15u);
    EXPECT_EQ(a.id(StreamRole::SENDER_FREE_SLOTS, 0, 4), 4u);
    // Nothing VC1 anywhere: no receiver, no senders, no downstream span.
    EXPECT_FALSE(a.has(StreamRole::RECEIVER_PKTS_SENT, 1, 0));
    EXPECT_FALSE(a.has(StreamRole::DOWNSTREAM_FREE_SLOTS, 1, 0));
}

TEST(StreamAssignmentTest, PinnedIdThirtyHasAtMostOneLiveConsumer) {
    CreditTransportPlan plan{};
    plan.vc1_uses_counters = true;
    plan.vc2_uses_counters = true;
    auto need = stream_requirements(express_full_placement(), plan);  // vc2_present == true
    need.tensix_relay_present = true;
    EXPECT_ANY_THROW(make_stream_assignment(need));
}

TEST(StreamAssignmentTest, EmittedNameSetIsExactlyTheKernelSet) {
    const auto a = make_stream_assignment(stream_requirements(legacy_2d_placement(), CreditTransportPlan{}));
    const auto names = emitted_names(a);
    // 3 receiver + 5 acked + 9 completed + 8 downstream + 2 pinned + 2 scratch,
    // derived from the declared extents rather than pinned as a count.
    EXPECT_EQ(names.size(), num_stream_register_names);
    EXPECT_TRUE(names.contains("TO_RECEIVER_0_PKTS_SENT_ID"));
    EXPECT_TRUE(names.contains("TO_RECEIVER_2_PKTS_SENT_ID"));
    EXPECT_TRUE(names.contains("TO_SENDER_8_PKTS_COMPLETED_ID"));
    EXPECT_TRUE(names.contains("VC2_RECEIVER_FREE_SLOTS_STREAM_ID"));
    EXPECT_TRUE(names.contains("TENSIX_RELAY_LOCAL_FREE_SLOTS_STREAM_ID"));
    EXPECT_TRUE(names.contains("MULTI_RISC_TEARDOWN_SYNC_STREAM_ID"));
    EXPECT_TRUE(names.contains("ETH_RETRAIN_LINK_SYNC_STREAM_ID"));
}

TEST(StreamAssignmentTest, BoundaryChipAgreementOnTheBoundaryOnlyChannel) {
    // A boundary fabric's five-wide VC0 maps channels 0..4 to ids 0..4 for every router, including
    // narrower mesh routers. The host-only VC0-counter/VC1-register plan keeps a VC1 completed group
    // present while testing these placement pins.
    CreditTransportPlan plan{};
    plan.vc0_uses_counters = true;  // VC0 credits on counters, VC1 left on registers
    const auto a = make_stream_assignment(stream_requirements(legacy_with_boundary_placement(), plan));
    EXPECT_EQ(a.id(StreamRole::SENDER_FREE_SLOTS, 0, 4), 4u);
    EXPECT_EQ(a.id(StreamRole::SENDER_FREE_SLOTS, 0, 3), 3u);
    // The flat base of VC1 follows the fabric max (5), not a narrower router's own count (4).
    EXPECT_EQ(a.sender_flat_base(1), 5u);
    EXPECT_EQ(a.id(StreamRole::SENDER_FREE_SLOTS, 1, 0), 19u);
}

TEST(StreamAssignmentTest, FreeSlotsEmitPlacementWhileAckedEmitsActivity) {
    // A router with 4 VC0 senders in a 5-wide fabric: the free-slots table still carries a real id
    // at index 4 (placement is fabric-scoped, so a downstream lookup resolves it), while the acked
    // table carries the sentinel there (activity is a transport-plan question, and VC0 is on
    // counters here).
    CreditTransportPlan plan{};
    plan.vc0_uses_counters = true;
    const auto a = make_stream_assignment(stream_requirements(legacy_with_boundary_placement(), plan));
    std::map<std::string, uint32_t> values;
    for (const auto& [name, value] : a.named_args()) {
        values.emplace(name, value);
    }
    EXPECT_EQ(a.sender_free_slots(0, 4), 4u);                            // real id: placement, not activity
    EXPECT_EQ(values["TO_SENDER_4_PKTS_ACKED_ID"], k_unused_stream_id);  // sentinel: activity
    EXPECT_FALSE(a.has(StreamRole::SENDER_PKTS_COMPLETED, 0, 0));
    EXPECT_TRUE(a.has(StreamRole::SENDER_PKTS_COMPLETED, 1, 0));
}

TEST(StreamAssignmentTest, InactiveConsumersEmitTheSentinel) {
    CreditTransportPlan plan{};
    plan.vc1_uses_counters = true;
    const auto a = make_stream_assignment(stream_requirements(express_vc1_absent_placement(), plan));
    std::map<std::string, uint32_t> values;
    for (const auto& [name, value] : a.named_args()) {
        values.emplace(name, value);
    }
    EXPECT_EQ(values["TO_SENDER_4_PKTS_ACKED_ID"], 10u);  // the formerly missing fifth ack
    // The worker-facing pin, agreeing with the header worker-space and ControlPlane read:
    EXPECT_EQ(a.sender_free_slots(0, 0), 0u);
    // Everything inactive emits the out-of-range sentinel, so no real register is ever clobbered
    // by an absent consumer.
    EXPECT_EQ(values["TO_RECEIVER_1_PKTS_SENT_ID"], k_unused_stream_id);
    EXPECT_EQ(values["VC1_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_1_STREAM_ID"], k_unused_stream_id);
    EXPECT_EQ(a.sender_free_slots(0, 5), k_unused_stream_id);
    EXPECT_EQ(values["VC2_RECEIVER_FREE_SLOTS_STREAM_ID"], k_unused_stream_id);
    EXPECT_EQ(values["TENSIX_RELAY_LOCAL_FREE_SLOTS_STREAM_ID"], k_unused_stream_id);
    // Scratch always emits the pinned ids.
    EXPECT_EQ(values["ETH_RETRAIN_LINK_SYNC_STREAM_ID"], 30u);
    EXPECT_EQ(values["MULTI_RISC_TEARDOWN_SYNC_STREAM_ID"], 31u);
}

}  // namespace
}  // namespace tt::tt_fabric
