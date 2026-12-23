// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Where a router's channels go in its buffer region, and the checks on it (graph/channel_placement.hpp).

#include "graph_test_support.hpp"

namespace tt::tt_fabric::graph {
namespace {

void expect_valid(
    const std::map<RouterKey, RouterLayout>& layouts, const RouterBudget& budget, const ChannelInventory& inv) {
    const auto lookup = index_inventory(inv);
    for (const auto& [router, layout] : layouts) {
        const auto problems = validate(layout, budget, inv, lookup);
        EXPECT_TRUE(problems.empty()) << to_string(router) << ": " << (problems.empty() ? "" : problems[0]);
    }
}

// A valid layout to break: interior chip 5's E router (worker, forwarding from W, N and S, receiver)
struct Breakable {
    Lowered lowered;
    ChannelInventory inv;
    RouterLayout layout;
};

Breakable breakable() {
    auto lowered = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    auto inv = build_inventory(lowered.graph, inventory_options(k2D));
    auto layout = place_all(inv).at(kSomeRouter);
    return Breakable{std::move(lowered), std::move(inv), std::move(layout)};
}

TEST(FabricChannelPlacement, EveryRouterOfAGalaxyMeshPlacesAndValidates) {
    const auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    const auto inv = build_inventory(g, inventory_options(k2D));
    const auto layouts = place_all(inv);
    EXPECT_EQ(layouts.size(), g.routers.size());
    expect_valid(layouts, kSmallBudget, inv);
    for (const auto& [router, layout] : layouts) {
        ASSERT_FALSE(layout.channels.empty());
        EXPECT_EQ(layout.channels.front().base, kSmallBudget.buffer_base);
        EXPECT_EQ(to_string(layout.channels.front().key), to_string(router) + "/vc0/worker");
        EXPECT_EQ(layout.channels.front().index, 0u);
        EXPECT_TRUE(layout.excluded.empty());
    }
    // corner chip 0's E router: worker, forwarding from S, then the receiver, contiguous
    const auto& layout = layouts.at(RouterKey{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::E}, 0});
    ASSERT_EQ(layout.channels.size(), 3u);
    EXPECT_EQ(to_string(layout.channels[1].key), "m0.c0.E.p0/vc0/fwd<S");
    EXPECT_EQ(layout.channels[1].index, 1u);
    EXPECT_EQ(layout.channels[2].bank, PlacedChannel::Bank::Receiver);
    for (size_t i = 1; i < layout.channels.size(); ++i) {
        EXPECT_EQ(
            layout.channels[i].base,
            layout.channels[i - 1].base + layout.channels[i - 1].slots * kSmallBudget.slot_bytes);
    }
}

TEST(FabricChannelPlacement, TheValidatorChecksAddressingAndBounds) {
    const auto b = breakable();
    ASSERT_EQ(b.layout.channels.size(), 5u);
    ASSERT_TRUE(validate(b.layout, kSmallBudget, b.inv).empty());
    const auto broken = [&](const std::function<void(RouterLayout&, RouterBudget&)>& edit, std::string_view text) {
        auto layout = b.layout;
        auto budget = kSmallBudget;
        edit(layout, budget);
        const auto problems = validate(layout, budget, b.inv);
        EXPECT_TRUE(mentions(problems, text)) << text << ": " << problems.size() << " other problems";
    };
    broken([](auto&, auto& budget) { budget.slot_bytes += 8; }, "slot size");
    broken([](auto& l, auto&) { l.channels[2].base += 8; }, "B aligned");
    broken([](auto& l, auto&) { l.channels[1].base = l.channels[0].base; }, "overlaps");
    broken(
        [](auto& l, auto& budget) { l.channels.back().base = budget.buffer_end - kSmallBudget.slot_bytes; },
        "outside the buffer region");
    broken([](auto& l, auto&) { l.channels[0].base -= 16; }, "outside the buffer region");
    broken(
        [](auto& l, auto& budget) { budget.buffer_end = budget.buffer_base + l.bytes_used - budget.slot_bytes; },
        "exceed the");
    broken([](auto& l, auto&) { l.bytes_free += 16; }, "do not account");
    broken([](auto& l, auto&) { l.channels[0].slots = 1; }, "outside [2, 127]");
    broken([](auto& l, auto&) { l.channels[4].slots = 128; }, "outside [2, 127]");
    // the last slot's address must fit 16 bits in 16 B units: a region reaching past 1 MiB
    const auto high = budget_of(4352, 81, 0xF0000);
    const auto far = place(allocate_routers(b.inv, kMeshTargets, 81).at(kSomeRouter), b.inv, high);
    EXPECT_TRUE(mentions(validate(far, high, b.inv), "does not fit 16 bits"));
}

TEST(FabricChannelPlacement, TheValidatorChecksProtocolCeilingsAndBanks) {
    const auto b = breakable();
    const auto broken = [&](const std::function<void(RouterLayout&)>& edit, std::string_view text) {
        auto layout = b.layout;
        edit(layout);
        const auto problems = validate(layout, kSmallBudget, b.inv);
        EXPECT_TRUE(mentions(problems, text)) << text << ": " << problems.size() << " other problems";
    };
    // sender positions: router-local, VC0 then VC1 then VC2
    broken([](auto& l) { l.channels[3].index = kMaxSenderPositions; }, "sender position 16");
    broken([](auto& l) { l.channels[3].index = 5; }, "not dense from 0");
    broken([](auto& l) { std::swap(l.channels[0].index, l.channels[1].index); }, "vc0/worker is at sender index 1");
    // two forwarding senders trade indices: still dense, worker still at 0, but off the canonical order (E, W, N, S)
    ASSERT_EQ(to_string(b.layout.channels[1].key), "m0.c5.E.p0/vc0/fwd<W");
    broken(
        [](auto& l) { std::swap(l.channels[1].index, l.channels[2].index); },
        "m0.c5.E.p0/vc0/fwd<W is at sender index 2, not its canonical index 1");
    broken(
        [](auto& l) {
            l.channels[1].vc = 3;
            l.channels[1].key.vc = 3;
        },
        "VC ids 0..2");
    broken([](auto& l) { l.channels[4].index = 1; }, "not its wire position");
    broken([](auto& l) { l.channels[4].bank = PlacedChannel::Bank::LocalQueue; }, "local queue bank");
}

TEST(FabricChannelPlacement, TheValidatorCountsDownstreamEntriesPerBank) {
    // a receiver on chip 0's E router (plane 0) forwarding into senders of other routers on its chip, each given as
    // (direction, plane, origin), plus one on another chip, which is no entry. Two banks of 4: the VC's own (plane 0)
    // and, on VC2 only, the inter-domain scatter bank (another plane: router_downstream.hpp vc2_scatter).
    using Entry = std::tuple<RoutingDirection, uint32_t, RoutingDirection>;
    const auto with_entries = [](uint32_t vc, const std::vector<Entry>& entries) {
        ChannelInventory inv;
        const RouterKey e{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::E}, 0};
        ChannelFacts rx{.key = {.router = e, .vc = vc, .role = ChannelRole::Receiver}, .channel = 0};
        ChannelFacts worker{
            .key = {.router = e, .vc = 0, .role = ChannelRole::Injection, .endpoint = InjectionEndpoint::Worker},
            .channel = 1};
        inv.channels = {rx, worker};
        auto all = entries;
        all.emplace_back(RoutingDirection::W, 0, RoutingDirection::E);  // on chip 1 below: no entry
        for (size_t i = 0; i < all.size(); ++i) {
            const bool other_chip = i + 1 == all.size();
            const auto& [d, plane, origin] = all[i];
            const RouterKey r{FabricNodeId(MeshId{0}, other_chip ? 1 : 0), PortDirection{d}, plane};
            ChannelFacts fwd{
                .key = {.router = r, .vc = vc, .role = ChannelRole::Forwarding, .origin = PortDirection{origin}},
                .channel = static_cast<ChannelIndex>(2 + i)};
            inv.channels[0].downstream.push_back(fwd.channel);
            inv.channels.push_back(fwd);
        }
        std::sort(inv.channels.begin(), inv.channels.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
        for (size_t i = 0; i < inv.channels.size(); ++i) {
            inv.index.emplace(inv.channels[i].key, i);
        }
        inv.wire.by_vc[vc] = vc == 0 ? 0 : 1;
        const auto layout = place(
            RouterAllocation{
                .router = e,
                .channels =
                    {AllocatedChannel{.key = worker.key, .slots = 8}, AllocatedChannel{.key = rx.key, .slots = 8}}},
            inv,
            kSmallBudget);
        EXPECT_EQ(downstream_entries(inv, rx.key).at(vc).size(), entries.size());
        return validate(layout, kSmallBudget, inv);
    };
    using D = RoutingDirection;
    const std::vector<Entry> four{{D::W, 0, D::E}, {D::N, 0, D::E}, {D::S, 0, D::E}, {D::Z, 0, D::E}};
    auto five = four;
    five.emplace_back(D::W, 0, D::N);  // a second sender on the W router
    EXPECT_TRUE(with_entries(0, four).empty());
    EXPECT_TRUE(mentions(with_entries(0, five), "5 downstream entries on VC 0"));
    auto off_plane = four;
    off_plane.emplace_back(D::W, 1, D::E);
    EXPECT_TRUE(
        mentions(with_entries(0, off_plane), "1 downstream entries on another plane on VC 0 (only VC2 scatters)"));
    // VC2: a down-plane side's live receiver scatters onto the partner plane: 3 own and 3 scatter entries are legal
    // (a half Galaxy with one plane down), 5 scatter entries are not
    std::vector<Entry> scatter{
        {D::W, 0, D::E}, {D::N, 0, D::E}, {D::S, 0, D::E}, {D::W, 1, D::E}, {D::N, 1, D::E}, {D::S, 1, D::E}};
    EXPECT_TRUE(with_entries(2, scatter).empty());
    scatter.emplace_back(D::Z, 1, D::E);
    scatter.emplace_back(D::W, 2, D::E);
    EXPECT_TRUE(mentions(with_entries(2, scatter), "5 scatter entries on VC 2 (at most 4)"));
}

TEST(FabricChannelPlacement, TheValidatorChecksCoverage) {
    const auto b = breakable();
    const auto broken = [&](const std::function<void(RouterLayout&)>& edit, std::string_view text) {
        auto layout = b.layout;
        edit(layout);
        const auto problems = validate(layout, kSmallBudget, b.inv);
        EXPECT_TRUE(mentions(problems, text)) << text << ": " << problems.size() << " other problems";
    };
    broken([](auto& l) { l.channels.erase(l.channels.begin() + 2); }, "placed 0 times");
    broken([](auto& l) { l.channels.push_back(l.channels[2]); }, "placed 2 times");
    broken(
        [&](auto& l) {
            auto foreign = l.channels[0];
            foreign.key = key_named(b.inv, "m0.c6.E.p0/vc0/worker");
            l.channels.push_back(foreign);
        },
        "not a storage channel this router owns");
    // an excluded receiver given bytes: the down plane's VC2 placeholder
    const auto lowered = lower_with_perimeter(chip0_north({true, false}));
    const auto inv = build_inventory(lowered.graph, inventory_options(perimeter_options(lowered.ports, false)));
    const RouterKey down{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 1};
    auto layout = place_all(inv).at(down);
    ASSERT_TRUE(validate(layout, kSmallBudget, inv).empty());
    ASSERT_EQ(layout.excluded.size(), 1u);
    layout.channels.back().slots -= 2;  // room for it: the channels have the whole region
    layout.channels.push_back(PlacedChannel{
        .key = layout.excluded[0].first,
        .bank = PlacedChannel::Bank::Receiver,
        .vc = 2,
        .index = *inv.wire.by_vc[2],
        .base = layout.channels.back().base + layout.channels.back().slots * kSmallBudget.slot_bytes,
        .slots = 2});
    const auto problems = validate(layout, kSmallBudget, inv);
    EXPECT_TRUE(mentions(problems, "excluded channel m0.c0.N.p1/vc2/rx holds bytes"));
    EXPECT_EQ(problems.size(), 1u) << "everything else about it is legal";
}

// Chip 0's N side with three live links and VC1, so plane 2's aux router
// relays its VC2 arrivals into a receive relay (a local queue) on plane 0's owner, and the owner's perimeter VC1
// receiver is excluded (an inter-domain link: the peer sends every VC into VC2).
struct OwnerWithRelay {
    Lowered lowered;
    ChannelInventory inv;
    RouterLayout layout;
};

OwnerWithRelay owner_with_relay() {
    auto lowered = lower_with_perimeter(chip0_north({true, true, true}), /*with_vc1=*/true);
    auto inv = build_inventory(lowered.graph, inventory_options(perimeter_options(lowered.ports, true)));
    auto layout = place_all(inv).at(kRelayOwner);
    return OwnerWithRelay{std::move(lowered), std::move(inv), std::move(layout)};
}

// Each edit of a valid layout must give exactly `count` problems, one of them mentioning `text`
void expect_problem(
    const RouterLayout& valid,
    const RouterBudget& budget,
    const ChannelInventory& inv,
    const std::function<void(RouterLayout&)>& edit,
    std::string_view text,
    size_t count = 1) {
    auto layout = valid;
    edit(layout);
    const auto problems = validate(layout, budget, inv);
    EXPECT_TRUE(mentions(problems, text))
        << text << ": " << problems.size() << " other problems" << (problems.empty() ? "" : ", first: " + problems[0]);
    EXPECT_EQ(problems.size(), count) << text;
}

PlacedChannel* local_queue(RouterLayout& layout) {
    for (auto& p : layout.channels) {
        if (p.bank == PlacedChannel::Bank::LocalQueue) {
            return &p;
        }
    }
    return nullptr;
}

TEST(FabricChannelPlacement, TheValidatorChecksLocalQueueIndices) {
    const auto o = owner_with_relay();
    ASSERT_TRUE(validate(o.layout, kSmallBudget, o.inv).empty());
    auto valid = o.layout;
    const auto* queue = local_queue(valid);
    ASSERT_NE(queue, nullptr);
    EXPECT_EQ(to_string(queue->key), "m0.c0.N.p0/vc2/receive_relay<m0.c0.N.p2");
    EXPECT_EQ(queue->index, 0u);
    // the only queue moved from index 0 to 99 (out of range, and off its canonical index)
    expect_problem(
        o.layout,
        kSmallBudget,
        o.inv,
        [](auto& l) { local_queue(l)->index = 99; },
        "receive_relay<m0.c0.N.p2 is at local queue index 99 (the router has 1 local queues)",
        2);
    expect_problem(
        o.layout, kSmallBudget, o.inv, [](auto& l) { local_queue(l)->index = 1; }, "not its canonical index 0", 2);

    // two queues on one router (a second feeder, plane 3, added to the inventory): uniqueness and canonical order
    auto inv = o.inv;
    auto extra = inv.at(queue->key);
    extra.key.feeder = RouterKey{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 3};
    extra.channel = static_cast<ChannelIndex>(inv.channels.size() + 1000);
    inv.channels.push_back(extra);
    std::sort(inv.channels.begin(), inv.channels.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    inv.index.clear();
    for (size_t i = 0; i < inv.channels.size(); ++i) {
        inv.index.emplace(inv.channels[i].key, i);
    }
    inv.queues.at(kRelayOwner).push_back(extra.key);
    const auto two = place_all(inv).at(kRelayOwner);
    ASSERT_TRUE(validate(two, kSmallBudget, inv).empty());
    std::vector<size_t> at;
    for (size_t i = 0; i < two.channels.size(); ++i) {
        if (two.channels[i].bank == PlacedChannel::Bank::LocalQueue) {
            at.push_back(i);
        }
    }
    ASSERT_EQ(at.size(), 2u);
    EXPECT_EQ(two.channels[at[0]].index, 0u);
    EXPECT_EQ(two.channels[at[1]].index, 1u);
    EXPECT_EQ(two.channels[at[1]].key, extra.key);
    expect_problem(
        two, kSmallBudget, inv, [&](auto& l) { l.channels[at[1]].index = 0; }, "shares local queue index 0", 2);
    expect_problem(
        two,
        kSmallBudget,
        inv,
        [&](auto& l) { std::swap(l.channels[at[0]].index, l.channels[at[1]].index); },
        "receive_relay<m0.c0.N.p2 is at local queue index 1, not its canonical index 0",
        2);
}

TEST(FabricChannelPlacement, TheValidatorChecksExclusionRecords) {
    const auto o = owner_with_relay();
    ASSERT_TRUE(validate(o.layout, kSmallBudget, o.inv).empty());
    ASSERT_EQ(o.layout.excluded.size(), 1u);
    const auto vc1_rx = to_string(o.layout.excluded[0].first);
    EXPECT_EQ(vc1_rx, "m0.c0.N.p0/vc1/rx");
    // the perimeter VC1 receiver's record cleared
    expect_problem(
        o.layout, kSmallBudget, o.inv, [](auto& l) { l.excluded.clear(); }, vc1_rx + " holds no storage but has no");
    expect_problem(
        o.layout, kSmallBudget, o.inv, [](auto& l) { l.excluded[0].second = " "; }, vc1_rx + " is excluded without");
    expect_problem(
        o.layout, kSmallBudget, o.inv, [](auto& l) { l.excluded[0].second = "policy"; }, "not the inventory's");
    expect_problem(
        o.layout,
        kSmallBudget,
        o.inv,
        [](auto& l) { l.excluded.push_back(l.excluded[0]); },
        vc1_rx + " has 2 exclusion records");
    expect_problem(
        o.layout,
        kSmallBudget,
        o.inv,
        [](auto& l) { l.excluded.emplace_back(l.channels[0].key, "policy"); },
        "m0.c0.N.p0/vc0/worker has an exclusion record but is not an owned channel without storage",
        2);  // and, being placed, "excluded channel ... holds bytes"
}

TEST(FabricChannelPlacement, TheRegionStartIs32BAligned) {
    static_assert(kRegionAlignment == FabricEriscDatamoverConfig::buffer_alignment);
    const auto o = owner_with_relay();
    // both region boundaries and every base shifted by 16 B (each base stays 16 B aligned)
    auto shifted = kSmallBudget;
    shifted.buffer_base += 16;
    shifted.buffer_end += 16;
    auto layout = o.layout;
    for (auto& p : layout.channels) {
        p.base += 16;
    }
    const auto problems = validate(layout, shifted, o.inv);
    EXPECT_TRUE(mentions(problems, "buffer region start 0x20010 is not 32 B aligned"));
    EXPECT_EQ(problems.size(), 1u) << "everything else about it is legal";
    // and place() refuses such a budget
    const auto allocation = allocate_routers(o.inv, kMeshTargets, 81).at(kRelayOwner);
    EXPECT_ANY_THROW(place(allocation, o.inv, shifted));
    auto odd_slot = kSmallBudget;
    odd_slot.slot_bytes += 8;
    EXPECT_ANY_THROW(place(allocation, o.inv, odd_slot));
}

// The definition of downstream_entries(), by a scan of the whole inventory (what the indexed form must reproduce)
std::map<uint32_t, std::vector<ChannelKey>> downstream_by_scan(const ChannelInventory& inv, const ChannelKey& rx) {
    const auto& facts = inv.at(rx);
    const std::set<ChannelIndex> downstream(facts.downstream.begin(), facts.downstream.end());
    std::map<uint32_t, std::vector<ChannelKey>> out;
    for (const auto& f : inv.channels) {
        // a receive relay's queue is a relay, not an entry
        if (downstream.contains(f.channel) && !(f.key.router == rx.router) && f.key.router.node == rx.router.node &&
            f.key.role != ChannelRole::ReceiveRelay) {
            out[f.key.vc].push_back(f.key);
        }
    }
    return out;
}

TEST(FabricChannelPlacement, IndexedDownstreamEntriesMatchAScan) {
    std::vector<std::pair<std::string, ChannelInventory>> fixtures;
    {
        const auto l = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
        fixtures.emplace_back("galaxy", build_inventory(l.graph, inventory_options(k2D)));
    }
    for (const auto& [name, up, vc1] :
         {std::make_tuple("down plane", std::vector<bool>{true, false}, false),
          std::make_tuple("relay owner", std::vector<bool>{true, true, true}, true),
          std::make_tuple("two aux", std::vector<bool>{true, true, true, true}, true)}) {
        const auto l = lower_with_perimeter(chip0_north(up), vc1);
        fixtures.emplace_back(name, build_inventory(l.graph, inventory_options(perimeter_options(l.ports, vc1))));
    }
    for (const auto& [name, inv] : fixtures) {
        const auto lookup = index_inventory(inv);
        size_t receivers = 0;
        size_t entries = 0;
        for (const auto& f : inv.channels) {
            if (f.key.role != ChannelRole::Receiver && f.key.role != ChannelRole::ReceiveRelay) {
                continue;
            }
            ++receivers;
            const auto indexed = downstream_entries(inv, lookup, f.key);
            EXPECT_EQ(indexed, downstream_by_scan(inv, f.key)) << name << ": " << to_string(f.key);
            for (const auto& [vc, keys] : indexed) {
                entries += keys.size();
            }
        }
        EXPECT_GT(receivers, 0u) << name;
        EXPECT_GT(entries, 0u) << name;
    }
    // a stale lookup is refused
    auto inv = fixtures[0].second;
    const auto lookup = index_inventory(inv);
    inv.channels.pop_back();
    EXPECT_ANY_THROW(downstream_entries(inv, lookup, inv.channels.front().key));
}

// `copies` disjoint copies of an inventory, copy k on mesh k with channel indices shifted by k * size (the
// scaling fixture: a lowered single-Galaxy inventory replicated with distinct mesh ids and remapped channel indices)
ChannelInventory replicated(const ChannelInventory& one, uint32_t copies) {
    const auto n = static_cast<ChannelIndex>(one.channels.size());
    ChannelIndex top = 0;
    for (const auto& f : one.channels) {
        top = std::max(top, f.channel + 1);
    }
    const auto move_router = [](RouterKey r, uint32_t k) {
        r.node = FabricNodeId(MeshId{*r.node.mesh_id + k}, r.node.chip_id);
        return r;
    };
    const auto move_key = [&](ChannelKey key, uint32_t k) {
        key.router = move_router(key.router, k);
        if (key.feeder) {
            key.feeder = move_router(*key.feeder, k);
        }
        return key;
    };
    ChannelInventory out;
    out.wire = one.wire;
    out.channels.reserve(size_t{n} * copies);
    for (uint32_t k = 0; k < copies; ++k) {
        const ChannelIndex shift = k * top;
        for (auto f : one.channels) {
            f.key = move_key(f.key, k);
            f.channel += shift;
            for (auto* list : {&f.producers, &f.downstream}) {
                for (auto& c : *list) {
                    c += shift;
                }
            }
            out.channels.push_back(std::move(f));
        }
        for (const auto& [router, queues] : one.queues) {
            for (const auto& key : queues) {
                out.queues[move_router(router, k)].push_back(move_key(key, k));
            }
        }
    }
    std::sort(out.channels.begin(), out.channels.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    for (size_t i = 0; i < out.channels.size(); ++i) {
        out.index.emplace(out.channels[i].key, i);
    }
    return out;
}

TEST(FabricChannelPlacement, ValidationIsLinearInTheInventory) {
    // the work check, independent of timing: validating every router of 16 Galaxy copies touches each router's own
    // channels and each receiver's edges once, so it reports the same problems (none) as one copy, router by router
    const auto l = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    const auto one = build_inventory(l.graph, inventory_options(k2D));
    const auto many = replicated(one, 16);
    ASSERT_EQ(many.channels.size(), 16 * one.channels.size());
    const auto layouts = place_all(many);
    EXPECT_EQ(layouts.size(), 16 * place_all(one).size());
    expect_valid(layouts, kSmallBudget, many);
}

TEST(FabricChannelPlacement, ADownPlaneKeepsWirePositionsAndScatter) {
    const auto lowered = lower_with_perimeter(chip0_north({true, false}));
    const auto inv = build_inventory(lowered.graph, inventory_options(perimeter_options(lowered.ports, false)));
    const auto layouts = place_all(inv);
    expect_valid(layouts, kSmallBudget, inv);
    const auto all_up = lower_with_perimeter(chip0_north({true, true}));
    const auto up_inv = build_inventory(all_up.graph, inventory_options(perimeter_options(all_up.ports, false)));
    const auto up_layouts = place_all(up_inv);
    expect_valid(up_layouts, kSmallBudget, up_inv);
    ASSERT_EQ(inv.wire.by_vc, up_inv.wire.by_vc);

    // the down router: its VC2 placeholder is excluded, holds no bytes, and no receiver takes its position
    const RouterKey down{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 1};
    const auto& d = layouts.at(down);
    ASSERT_EQ(d.excluded.size(), 1u);
    EXPECT_EQ(to_string(d.excluded[0].first), "m0.c0.N.p1/vc2/rx");
    EXPECT_EQ(placed(d, "m0.c0.N.p1/vc2/rx"), nullptr);
    for (const auto& p : d.channels) {
        EXPECT_EQ(p.bank, PlacedChannel::Bank::Sender) << to_string(p.key);
    }
    // every receiver anywhere sits at the same position as with every link up
    for (const auto& [router, layout] : layouts) {
        for (const auto& p : layout.channels) {
            if (p.bank == PlacedChannel::Bank::Receiver) {
                EXPECT_EQ(p.index, *inv.wire.by_vc[p.vc]) << to_string(p.key);
                if (const auto* up = placed(up_layouts.at(router), to_string(p.key))) {
                    EXPECT_EQ(up->index, p.index);
                }
            }
        }
    }
    // the live router's VC2 receiver keeps its scatter downstreams onto both planes, within the entry limit
    const auto live_rx = key_named(inv, "m0.c0.N.p0/vc2/rx");
    ASSERT_NE(placed(layouts.at(live_rx.router), "m0.c0.N.p0/vc2/rx"), nullptr);
    EXPECT_EQ(placed(layouts.at(live_rx.router), "m0.c0.N.p0/vc2/rx")->index, 1u);
    const auto entries = downstream_entries(inv, live_rx);
    ASSERT_TRUE(entries.contains(2));
    std::set<uint32_t> planes_reached;
    for (const auto& [vc, keys] : entries) {
        EXPECT_LE(keys.size(), kMaxDownstreamPerVc);
        for (const auto& k : keys) {
            planes_reached.insert(k.router.plane);
        }
    }
    EXPECT_EQ(planes_reached, (std::set<uint32_t>{0, 1}));
    const auto up_entries = downstream_entries(up_inv, key_named(up_inv, "m0.c0.N.p0/vc2/rx"));
    EXPECT_GT(entries.at(2).size(), up_entries.at(2).size()) << "the scatter adds the down plane's entries";
}

TEST(FabricChannelPlacement, APerimeterVc1ReceiverHoldsNoBytes) {
    const auto lowered = lower_with_perimeter(chip0_north({true, true}), /*with_vc1=*/true);
    const auto inv = build_inventory(lowered.graph, inventory_options(perimeter_options(lowered.ports, true)));
    const auto layouts = place_all(inv);
    expect_valid(layouts, kSmallBudget, inv);
    for (uint32_t plane : {0u, 1u}) {
        const RouterKey perimeter{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, plane};
        const auto& layout = layouts.at(perimeter);
        ASSERT_EQ(layout.excluded.size(), 1u);
        EXPECT_EQ(layout.excluded[0].first.vc, 1u);
        EXPECT_EQ(placed(layout, to_string(layout.excluded[0].first)), nullptr);
        size_t vc1_senders = 0;
        for (const auto& p : layout.channels) {
            EXPECT_FALSE(p.vc == 1 && p.bank != PlacedChannel::Bank::Sender) << to_string(p.key);
            if (p.vc == 1 && p.key.role == ChannelRole::Forwarding) {
                EXPECT_GE(p.slots, 2u);
                ++vc1_senders;
            }
        }
        EXPECT_GT(vc1_senders, 0u);
        const auto* vc2_rx = placed(layout, to_string(perimeter) + "/vc2/rx");
        ASSERT_NE(vc2_rx, nullptr);
        EXPECT_EQ(vc2_rx->index, 2u) << "VC1's position stays assigned, with no bytes";
    }
}

}  // namespace
}  // namespace tt::tt_fabric::graph
