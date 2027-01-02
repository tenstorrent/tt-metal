// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// How one router's buffer slots are shared among its channels (graph/channel_allocator.hpp).

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>

#include "tt_metal/fabric/builder/fabric_trid_allocator.hpp"
#include "tt_metal/fabric/graph/channel_allocator.hpp"
#include "tt_metal/fabric/graph/channel_inventory.hpp"
#include "tt_metal/fabric/graph/channel_targets.hpp"
#include "tt_metal/fabric/graph/fabric_graph_inputs.hpp"
#include "tt_metal/fabric/graph/fabric_wiring_rules.hpp"
#include "tt_metal/fabric/graph/logical_graph_lowering.hpp"
#include "tt_metal/fabric/graph/router_limits.hpp"

namespace tt::tt_fabric::graph {
namespace {

const RouterKey kRouter{.node = FabricNodeId(MeshId{0}, 5), .direction = PortDirection{RoutingDirection::E}};

ChannelKey worker(uint32_t vc = 0) {
    return {.router = kRouter, .vc = vc, .role = ChannelRole::Injection, .endpoint = InjectionEndpoint::Worker};
}
ChannelKey host_rdma() {
    return {.router = kRouter, .vc = 0, .role = ChannelRole::Injection, .endpoint = InjectionEndpoint::HostRdma};
}
ChannelKey fwd(uint32_t vc, RoutingDirection from) {
    return {.router = kRouter, .vc = vc, .role = ChannelRole::Forwarding, .origin = PortDirection{from}};
}
ChannelKey rx(uint32_t vc) { return {.router = kRouter, .vc = vc, .role = ChannelRole::Receiver}; }
ChannelKey send_relay(uint32_t vc) { return {.router = kRouter, .vc = vc, .role = ChannelRole::SendRelay}; }
ChannelKey receive_relay(uint32_t vc) {
    return {
        .router = kRouter,
        .vc = vc,
        .role = ChannelRole::ReceiveRelay,
        .feeder = RouterKey{.node = kRouter.node, .direction = kRouter.direction, .plane = 2}};
}

struct Channel {
    ChannelKey key;
    uint32_t target = 0;
};
using Channels = std::vector<Channel>;
using Allocated = std::vector<AllocatedChannel>;

// ring_vcs: the VCs whose rings the router is on. has_rings: its fabric has rings, maybe not through this router.
Allocated shared(
    const Channels& channels, uint32_t budget, const std::set<uint32_t>& ring_vcs = {}, bool has_rings = false) {
    const TargetConditions conditions{.has_rings = has_rings || !ring_vcs.empty()};
    Allocated out;
    for (const auto& c : channels) {
        out.push_back({.key = c.key, .needs = needs_at(c.key, ring_vcs.contains(c.key.vc), c.target, conditions)});
    }
    allocate_router(out, budget);
    return out;
}

std::map<ChannelKey, uint32_t> slots_by_key(const Allocated& channels) {
    std::map<ChannelKey, uint32_t> out;
    for (const auto& c : channels) {
        out[c.key] = c.slots;
    }
    return out;
}

uint32_t total(const Allocated& channels) {
    uint32_t sum = 0;
    for (const auto& c : channels) {
        sum += c.slots;
    }
    return sum;
}

constexpr auto N = RoutingDirection::N;
constexpr auto E = RoutingDirection::E;
constexpr auto S = RoutingDirection::S;
constexpr auto W = RoutingDirection::W;
constexpr auto Z = RoutingDirection::Z;

// Worked examples: a router's (channel, target) list, the slots its region holds, and the slots each channel gets.
struct Example {
    std::string name;
    Channels channels;
    uint32_t budget;
    std::set<uint32_t> ring_vcs;
    std::vector<uint32_t> slots;
    bool has_rings = false;  // though this router is on none
};

const std::vector<Example>& examples() {
    static const std::vector<Example> rows = {
        {"line, exactly the targets", {{worker(), 18}, {fwd(0, S), 16}, {rx(0), 16}}, 50, {}, {18, 16, 16}},
        // past the targets a receiver grows by whole completion groups: 28, not 26
        {"line, slots left over", {{worker(), 18}, {fwd(0, S), 16}, {rx(0), 16}}, 81, {}, {28, 25, 28}},
        // a ring's receiver stops at what a sender entering the ring uses, 16
        {"ring, slots left over", {{worker(), 18}, {fwd(0, S), 16}, {rx(0), 16}}, 81, {0}, {34, 31, 16}},
        {"ring, 8 KB packets, slots left over", {{worker(), 10}, {fwd(0, S), 10}, {rx(0), 7}}, 43, {0}, {16, 16, 11}},
        {"ring, 8 KB packets, more slots left over",
         {{worker(), 10}, {fwd(0, S), 10}, {rx(0), 7}},
         81,
         {0},
         {33, 32, 16}},
        {"line, small packets, a receiver at its most",
         {{worker(), 18}, {fwd(0, S), 17}, {rx(0), 16}},
         107,
         {},
         {39, 36, 32}},
        {"line, 8 KB packets, slots left over", {{worker(), 10}, {fwd(0, S), 10}, {rx(0), 7}}, 43, {}, {16, 15, 12}},
        {"mesh, a few slots left over",
         {{worker(), 18}, {fwd(0, W), 17}, {fwd(0, E), 17}, {fwd(0, N), 17}, {fwd(0, S), 17}, {rx(0), 16}},
         107,
         {},
         {19, 17, 17, 17, 17, 20}},
        {"line, scarce", {{worker(), 18}, {fwd(0, S), 16}, {rx(0), 16}}, 43, {}, {15, 14, 14}},
        {"line, small targets", {{worker(), 5}, {fwd(0, S), 6}, {rx(0), 8}}, 43, {}, {11, 12, 20}},
        {"mesh, scarce",
         {{worker(), 18}, {fwd(0, W), 16}, {fwd(0, N), 16}, {fwd(0, S), 16}, {rx(0), 16}},
         43,
         {},
         {10, 9, 8, 8, 8}},
        {"mesh with VC2, scarce",
         {{worker(), 18},
          {host_rdma(), 16},
          {fwd(0, N), 16},
          {rx(0), 16},
          {fwd(2, W), 4},
          {fwd(2, N), 4},
          {fwd(2, S), 4},
          {rx(2), 4}},
         43,
         {},
         {10, 8, 8, 8, 2, 2, 2, 3}},
        {"three VCs, scarce",
         {{worker(), 18},
          {host_rdma(), 16},
          {fwd(0, N), 16},
          {rx(0), 16},
          {fwd(1, N), 10},
          {rx(1), 8},
          {fwd(2, W), 4},
          {fwd(2, N), 4},
          {fwd(2, S), 4},
          {fwd(2, Z), 4},
          {rx(2), 4}},
         43,
         {},
         {7, 6, 6, 7, 4, 3, 2, 2, 2, 2, 2}},
        {"VC2 alone, slots left over",
         {{fwd(2, E), 4}, {fwd(2, W), 4}, {fwd(2, N), 4}, {fwd(2, Z), 4}, {rx(2), 4}},
         43,
         {},
         {9, 8, 8, 8, 10}},
        // an express chord's router: the receiver gets its target, its senders keep 12 or more (measured, the faster
        // split)
        {"ring, scarce",
         {{worker(), 18}, {fwd(0, W), 16}, {fwd(0, N), 16}, {fwd(0, S), 16}, {fwd(0, Z), 16}, {rx(0), 16}},
         81,
         {0},
         {14, 13, 13, 13, 12, 16}},
        // the same with VC1 and all seven senders: its worker keeps 12 and its forwards 9 (measured, no flow slower
        // than stock)
        {"ring, two VCs, scarce",
         {{worker(), 18},
          {fwd(0, W), 16},
          {fwd(0, N), 16},
          {fwd(0, S), 16},
          {rx(0), 16},
          {fwd(1, W), 10},
          {fwd(1, N), 10},
          {fwd(1, S), 10},
          {rx(1), 8}},
         81,
         {0, 1},
         {12, 9, 9, 9, 16, 6, 6, 6, 8}},
        // an express mesh's, with a fourth forward per VC: too short for every channel to have enough (measured, no
        // flow slower than stock; with the receiver at 16 and VC1's forwards at 2 and 3 VC1 lost half its speed)
        {"ring, two VCs, nine senders, scarce",
         {{worker(), 18},
          {fwd(0, W), 16},
          {fwd(0, N), 16},
          {fwd(0, S), 16},
          {fwd(0, Z), 16},
          {rx(0), 16},
          {fwd(1, W), 10},
          {fwd(1, N), 10},
          {fwd(1, S), 10},
          {fwd(1, Z), 10},
          {rx(1), 8}},
         81,
         {0, 1},
         {10, 9, 9, 8, 8, 9, 5, 5, 5, 5, 8}},
        // 8 KB packets on a torus: the receiver's target is 7, a ring's minimum is 8
        {"ring, large packets, scarce",
         {{worker(), 10}, {fwd(0, W), 10}, {fwd(0, N), 10}, {fwd(0, S), 10}, {rx(0), 7}},
         43,
         {0},
         {9, 9, 9, 8, 8}},
        {"the same off a ring",
         {{worker(), 18}, {fwd(0, W), 16}, {fwd(0, N), 16}, {fwd(0, S), 16}, {fwd(0, Z), 16}, {rx(0), 16}},
         81,
         {},
         {15, 13, 13, 13, 13, 14}},
        {"off a ring, in a fabric with rings",
         {{worker(), 18}, {fwd(0, W), 16}, {fwd(0, N), 16}, {fwd(0, S), 16}, {fwd(0, Z), 16}, {rx(0), 16}},
         81,
         {},
         {14, 13, 13, 13, 12, 16},
         true},
        // VC1 and all seven senders off a ring, with the targets of a 4 KB fabric (both measured, no flow slower than
        // stock)
        {"mesh, two VCs, scarce",
         {{worker(), 18},
          {fwd(0, W), 17},
          {fwd(0, N), 17},
          {fwd(0, S), 17},
          {rx(0), 16},
          {fwd(1, W), 10},
          {fwd(1, N), 10},
          {fwd(1, S), 10},
          {rx(1), 8}},
         81,
         {},
         {12, 11, 11, 11, 10, 7, 7, 7, 5}},
        {"off a ring, in a fabric with rings, two VCs, scarce",
         {{worker(), 18},
          {fwd(0, W), 17},
          {fwd(0, N), 17},
          {fwd(0, S), 17},
          {rx(0), 16},
          {fwd(1, W), 10},
          {fwd(1, N), 10},
          {fwd(1, S), 10},
          {rx(1), 8}},
         81,
         {},
         {12, 10, 10, 10, 16, 6, 6, 6, 5},
         true},
        // nine senders off a ring: in proportion the worker had 10, too few for a receiver of 16 across the link, and
        // VC1's first forward 6 (12 and 5 measured, one hop level with stock)
        {"off a ring, in a fabric with rings, two VCs, nine senders, scarce",
         {{worker(), 18},
          {fwd(0, W), 17},
          {fwd(0, N), 17},
          {fwd(0, S), 17},
          {fwd(0, Z), 17},
          {rx(0), 16},
          {fwd(1, W), 10},
          {fwd(1, N), 10},
          {fwd(1, S), 10},
          {fwd(1, Z), 10},
          {rx(1), 8}},
         81,
         {},
         {12, 9, 9, 9, 9, 8, 5, 5, 5, 5, 5},
         true},
        // too short for that: the receiver shares, as in a fabric without rings
        {"ring, very scarce",
         {{worker(), 18}, {fwd(0, W), 16}, {fwd(0, N), 16}, {fwd(0, S), 16}, {rx(0), 16}},
         54,
         {0},
         {12, 11, 10, 10, 11}},
        {"ring, very scarce, more channels",
         {{worker(), 18}, {fwd(0, E), 16}, {fwd(0, N), 16}, {fwd(0, S), 16}, {fwd(0, W), 16}, {rx(0), 16}},
         57,
         {0},
         {12, 9, 9, 9, 9, 9}},
    };
    return rows;
}

TEST(FabricChannelAllocator, WorkedExamples) {
    for (const auto& e : examples()) {
        SCOPED_TRACE(e.name);
        const auto got = slots_by_key(shared(e.channels, e.budget, e.ring_vcs, e.has_rings));
        ASSERT_EQ(got.size(), e.channels.size());
        for (size_t i = 0; i < e.channels.size(); ++i) {
            EXPECT_EQ(got.at(e.channels[i].key), e.slots[i]) << to_string(e.channels[i].key);
        }
    }
}

TEST(FabricChannelAllocator, ResultsDoNotDependOnInputOrder) {
    std::mt19937 rng(7);
    for (const auto& e : examples()) {
        SCOPED_TRACE(e.name);
        const auto want = shared(e.channels, e.budget, e.ring_vcs, e.has_rings);
        for (int i = 0; i < 50; ++i) {
            auto channels = e.channels;
            std::shuffle(channels.begin(), channels.end(), rng);
            const auto got = shared(channels, e.budget, e.ring_vcs, e.has_rings);
            ASSERT_EQ(got.size(), want.size());
            for (size_t c = 0; c < got.size(); ++c) {
                ASSERT_EQ(got[c].key, want[c].key);
                ASSERT_EQ(got[c].slots, want[c].slots);
            }
        }
    }
}

// Whatever the targets and the budget: no channel is below the minimum, none passes its target while another is short
// of its own, a receiver stays within its limit and past its target ends on a whole completion group, and slots are
// left over only where no channel can take them.
TEST(FabricChannelAllocator, EveryFeasibleRouterIsFilled) {
    const std::vector<ChannelKey> keys = {
        worker(),
        host_rdma(),
        fwd(0, E),
        fwd(0, W),
        fwd(0, N),
        fwd(0, S),
        rx(0),
        fwd(1, N),
        fwd(1, S),
        rx(1),
        worker(2),
        fwd(2, W),
        send_relay(2),
        rx(2),
        receive_relay(2)};
    std::mt19937 rng(11);
    const auto pick = [&rng](uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng); };
    for (int t = 0; t < 2000; ++t) {
        auto some = keys;
        std::shuffle(some.begin(), some.end(), rng);
        some.resize(pick(1, keys.size()));
        Channels channels;
        const std::set<uint32_t> ring_vcs = t % 2 == 0 ? std::set<uint32_t>{} : std::set<uint32_t>{0, 1};
        uint32_t targets = 0;
        uint32_t wanted = 0;  // the targets, and a ring receiver's minimum where that is more
        uint32_t ring_receivers = 0;
        for (const auto& k : some) {
            channels.push_back({.key = k, .target = pick(kMinChannelSlots, 24)});
            targets += channels.back().target;
            const bool ring_receiver = k.role == ChannelRole::Receiver && ring_vcs.contains(k.vc);
            ring_receivers += ring_receiver;
            wanted += ring_receiver ? std::max(channels.back().target, kRingReceiverSlots) : channels.back().target;
        }
        const uint32_t minimum = some.size() * kMinChannelSlots;
        const uint32_t budget = minimum + pick(0, 100);
        const auto got = shared(channels, budget, ring_vcs);
        bool sender_can_grow = false;
        for (const auto& c : got) {
            const bool on_ring = ring_vcs.contains(c.key.vc);
            const uint32_t target = c.needs.full_rate;
            const bool ring_receiver = on_ring && c.key.role == ChannelRole::Receiver;
            ASSERT_GE(
                c.slots,
                ring_receiver ? std::min(kRingReceiverSlots, kMinChannelSlots + (budget - minimum) / ring_receivers)
                              : kMinChannelSlots)
                << to_string(c.key) << " of " << budget;
            const bool receiver = c.key.role == ChannelRole::Receiver || c.key.role == ChannelRole::ReceiveRelay;
            ASSERT_LE(
                c.slots,
                !receiver ? kMaxChannelSlots
                : on_ring ? std::max(target, kMostRingReceiverSlots)
                          : std::max(target, kMostReceiverSlots));
            if (c.slots > target && (!receiver || !on_ring || c.slots > kRingReceiverSlots)) {
                ASSERT_GT(budget, targets) << to_string(c.key);
                ASSERT_TRUE(
                    !receiver || on_ring || c.slots % trid_allocator::completion_group_size({.slots = c.slots}) == 0)
                    << to_string(c.key) << " " << c.slots;
            } else if (c.slots < target) {
                ASSERT_LT(budget, wanted) << to_string(c.key);
            }
            sender_can_grow |= !receiver && c.slots < kMaxChannelSlots;
        }
        ASSERT_LE(total(got), budget);
        ASSERT_TRUE(total(got) == budget || !sender_can_grow);
        ASSERT_ANY_THROW(shared(channels, minimum - 1));
    }
}

// On every VC and for every role: no channel has more than enough while another has less, but for a ring's floors.
TEST(FabricChannelAllocator, NoneHasMoreThanEnoughWhileAnotherHasLess) {
    size_t short_routers = 0;
    size_t filled = 0;
    for (const bool has_rings : {false, true}) {
        for (const std::set<uint32_t>& ring_vcs : {std::set<uint32_t>{}, {0}, {0, 1}}) {
            for (size_t fwd1 = 0; fwd1 <= 4; ++fwd1) {
                for (const bool with_vc2 : {false, true}) {
                    Channels channels = {
                        {worker(), 18}, {fwd(0, W), 17}, {fwd(0, N), 17}, {fwd(0, S), 17}, {rx(0), 16}};
                    const std::vector<RoutingDirection> from = {W, N, S, Z};
                    for (size_t i = 0; i < fwd1; ++i) {
                        channels.push_back({fwd(1, from[i]), 10});
                    }
                    if (fwd1 == 4) {
                        channels.push_back({fwd(0, Z), 17});
                    }
                    if (fwd1 > 0) {
                        channels.push_back({rx(1), 8});
                    }
                    if (with_vc2) {
                        channels.insert(channels.end(), {{worker(2), 4}, {fwd(2, W), 4}, {rx(2), 4}});
                    }
                    for (uint32_t budget = 40; budget <= 110; ++budget) {
                        const auto got = shared(channels, budget, ring_vcs, has_rings);
                        const auto less = std::find_if(
                            got.begin(), got.end(), [](const auto& c) { return c.slots < c.needs.enough; });
                        const auto more = std::find_if(
                            got.begin(), got.end(), [](const auto& c) { return c.slots > c.needs.enough; });
                        ASSERT_TRUE(less == got.end() || more == got.end())
                            << to_string(less->key) << " has " << less->slots << " of " << less->needs.enough << ", "
                            << to_string(more->key) << " " << more->slots << " of " << more->needs.enough << " at "
                            << budget;
                        short_routers += less != got.end();
                        filled += less == got.end();
                    }
                }
            }
        }
    }
    EXPECT_GT(short_routers, 100u);
    EXPECT_GT(filled, 100u);
}

TEST(FabricChannelAllocator, AnInfeasibleRouterNamesItsChannels) {
    try {
        shared({{worker(), 18}, {fwd(0, S), 16}, {rx(0), 16}}, 5);
        FAIL() << "three channels of two slots fit in five";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find(to_string(fwd(0, S))), std::string::npos) << e.what();
    }
    EXPECT_ANY_THROW(shared({{worker(), kMinChannelSlots - 1}}, 43));
    EXPECT_ANY_THROW(shared({{worker(), kMaxChannelSlots + 1}}, 200));
}

// Needs that contradict each other are refused by name, before any slot is shared out.
TEST(FabricChannelAllocator, RefusesNeedsThatContradict) {
    const auto allocate = [](DepthNeeds needs) {
        Allocated channels = {{.key = rx(0), .needs = needs}};
        allocate_router(channels, 140);
        return channels.front().slots;
    };
    const std::vector<DepthNeeds> bad = {
        {.full_rate = 4, .floor = 8, .most = 4},
        {.full_rate = 16, .most = 8, .limits_its_vc = true},
        {.full_rate = 10, .most = kMaxChannelSlots + 3},
        {.full_rate = 10, .floor = kMinChannelSlots - 1},
        {.full_rate = kMinChannelSlots - 1},
        {.full_rate = 10, .enough = 11},
        {.full_rate = 10, .enough = kMinChannelSlots - 1},
    };
    for (const auto& needs : bad) {
        try {
            allocate(needs);
            ADD_FAILURE() << "accepted full rate " << needs.full_rate << ", floor " << needs.floor << ", most "
                          << needs.most;
        } catch (const std::exception& e) {
            EXPECT_THAT(e.what(), ::testing::HasSubstr(to_string(rx(0)) + "'s needs contradict"));
        }
    }
    // a floor past the full rate is no contradiction: an 8 KB ring's receiver
    EXPECT_EQ(allocate({.full_rate = 7, .floor = 8, .most = 16}), 16);
}

TEST(FabricChannelAllocator, ARingReceiverGetsItsFloorWhereItFits) {
    const Channels channels = {{worker(), 18}, {fwd(0, E), 16}, {fwd(0, W), 16}, {rx(0), 16}, {rx(2), 4}};
    // 5 channels x 2 = 10; the floor needs 6 more
    EXPECT_EQ(slots_by_key(shared(channels, 16, {0})).at(rx(0)), kRingReceiverSlots);
    EXPECT_LT(slots_by_key(shared(channels, 15, {0})).at(rx(0)), kRingReceiverSlots);
    EXPECT_LT(slots_by_key(shared(channels, 16)).at(rx(0)), kRingReceiverSlots);
}

// Large packets: the receiver's target is under a ring's minimum, and the senders' share stops at their targets
TEST(FabricChannelAllocator, ARingReceiverKeepsItsFloorPastItsTarget) {
    const Channels channels = {
        {worker(), 10}, {fwd(0, W), 10}, {fwd(0, N), 10}, {fwd(0, S), 10}, {fwd(0, Z), 10}, {rx(0), 7}};
    const auto enough = slots_by_key(shared(channels, 57, {0}));
    EXPECT_EQ(enough.at(rx(0)), kRingReceiverSlots);
    EXPECT_EQ(enough.at(worker()), 10u);
    EXPECT_EQ(slots_by_key(shared(channels, 43, {0})).at(rx(0)), kRingReceiverSlots);
    EXPECT_LT(slots_by_key(shared(channels, 43)).at(rx(0)), kRingReceiverSlots);
}

// VC0 and VC1 both on rings, 13 KB packets and up: too few slots for two floors, so neither ring is left at the minimum
TEST(FabricChannelAllocator, TwoRingsShareAShortFloor) {
    const Channels channels = {
        {worker(), 10},
        {fwd(0, W), 10},
        {fwd(0, N), 10},
        {fwd(0, S), 10},
        {rx(0), 7},
        {fwd(1, W), 6},
        {fwd(1, N), 6},
        {fwd(1, S), 6},
        {rx(1), 7}};
    const auto receivers = [&](uint32_t budget) {
        const auto got = slots_by_key(shared(channels, budget, {0, 1}));
        return std::pair{got.at(rx(0)), got.at(rx(1))};
    };
    // 9 channels x 2 = 18; two floors need 12 more
    EXPECT_EQ(receivers(23), std::pair(5u, 4u));
    EXPECT_EQ(receivers(25), std::pair(6u, 5u));
    EXPECT_EQ(receivers(26), std::pair(6u, 6u));
    EXPECT_EQ(receivers(30), std::pair(kRingReceiverSlots, kRingReceiverSlots));
}

TEST(FabricChannelAllocator, TheShortfallNamesTheWorstChannel) {
    std::map<RouterKey, RouterAllocation> routers;
    routers[kRouter] = {.router = kRouter, .channels = shared({{worker(), 18}, {rx(0), 16}}, 40)};
    EXPECT_NE(describe_shortfall(routers).find("all 1 routers"), std::string::npos) << describe_shortfall(routers);
    routers[kRouter].channels = {
        {.key = worker(), .needs = {.full_rate = 18}, .slots = 9},
        {.key = rx(0), .needs = {.full_rate = 16}, .slots = 12}};
    const auto text = describe_shortfall(routers);
    EXPECT_NE(text.find("1 of 1 routers are short"), std::string::npos) << text;
    EXPECT_NE(text.find(to_string(worker()) + " the most: 9 of 18"), std::string::npos) << text;
}

TEST(FabricChannelAllocator, ChannelsAreInBankOrder) {
    Channels channels = {
        {send_relay(2), 4},
        {fwd(0, Z), 16},
        {fwd(0, S), 16},
        {fwd(0, N), 16},
        {fwd(0, W), 16},
        {fwd(0, E), 16},
        {host_rdma(), 16},
        {worker(), 18},
        {rx(2), 4},
        {receive_relay(2), 4},
        {rx(0), 16},
    };
    std::vector<ChannelKey> order;
    for (const auto& c : shared(channels, 43)) {
        order.push_back(c.key);
    }
    EXPECT_EQ(
        order,
        (std::vector<ChannelKey>{
            rx(0),
            rx(2),
            receive_relay(2),
            worker(),
            host_rdma(),
            fwd(0, E),
            fwd(0, W),
            fwd(0, N),
            fwd(0, S),
            fwd(0, Z),
            send_relay(2)}));
}

TEST(FabricChannelAllocator, EveryOwnedRouterOfAGalaxyMeshAllocates) {
    const char* home = std::getenv("TT_METAL_HOME");
    ASSERT_NE(home, nullptr) << "TT_METAL_HOME must point at the tt-metal checkout";
    const auto mgd = std::filesystem::path(home) /
                     "tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_mesh_graph_descriptor.textproto";
    MeshGraph mesh_graph(tt::tt_metal::ClusterType::BLACKHOLE_GALAXY, mgd.string());
    const WiringOptions options{.topology = Topology::Mesh};
    const auto ports = ports_from_mesh_graph(mesh_graph, options.express_axis);
    const auto g = lower_to_logical(ports, *stock_wiring_rules(ports, options));
    const auto owns = [](const FabricNodeId& n) { return n.chip_id < 16; };
    const auto inventory = build_inventory(g, InventoryOptions{.owns = owns});
    const TargetConditions conditions{.max_payload_bytes = 8192, .is_2d = true};
    const auto routers = allocate_routers(inventory, depth_needs(inventory, conditions), 43);

    size_t stored = 0;
    for (const auto& f : inventory.channels) {
        stored += holds_storage(f);
    }
    for (const auto& [key, router] : routers) {
        EXPECT_TRUE(owns(key.node)) << to_string(key);
        EXPECT_EQ(router.router, key);
        for (const auto& c : router.channels) {
            EXPECT_EQ(c.needs.full_rate, full_rate_target(inventory.at(c.key), conditions)) << to_string(c.key);
        }
        stored -= router.channels.size();
    }
    EXPECT_EQ(stored, 0u);
    // corner chip 0's E router: worker, forwarding from S, receiver
    const RouterKey corner{.node = FabricNodeId(MeshId{0}, 0), .direction = PortDirection{E}};
    std::vector<std::string> names;
    for (const auto& c : routers.at(corner).channels) {
        names.push_back(to_string(c.key));
    }
    const auto r = to_string(corner);
    EXPECT_EQ(names, (std::vector<std::string>{r + "/vc0/rx", r + "/vc0/worker", r + "/vc0/fwd<S"}));
}

}  // namespace
}  // namespace tt::tt_fabric::graph
