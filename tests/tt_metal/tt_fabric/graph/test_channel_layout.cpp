// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// A placed router as every connection to it reads it: slots and registers (graph/channel_layout.hpp).

#include "graph_test_support.hpp"

namespace tt::tt_fabric::graph {
namespace {

const PlacedChannel* placed_key(const RouterLayout& layout, const ChannelKey& key) {
    for (const auto& p : layout.channels) {
        if (p.key == key) {
            return &p;
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------- the channel layout every connection reads

// The packets-received registers the builder resolves for a mesh (FabricBuilderContext::compute_stream_assignment):
// the stream table from the family's per-VC maxima, here read off the inventory, with a per-mesh offset to inject a
// disagreement between meshes
std::shared_ptr<StreamAssignment> stream_table(const ChannelInventory& inv, bool vc2_forwards, bool by_role = false) {
    std::array<uint32_t, builder_config::MAX_NUM_VCS> rx{};
    std::map<RouterKey, std::array<uint32_t, builder_config::MAX_NUM_VCS>> tx_per_router;
    for (const auto& f : inv.channels) {
        if (f.key.role == ChannelRole::Receiver) {
            rx[f.key.vc] = 1;
        } else if (f.key.role != ChannelRole::ReceiveRelay) {
            ++tx_per_router[f.key.router][f.key.vc];
        }
    }
    std::array<uint32_t, builder_config::MAX_NUM_VCS> tx{};
    for (const auto& [router, counts] : tx_per_router) {
        for (size_t vc = 0; vc < tx.size(); ++vc) {
            tx[vc] = std::max(tx[vc], counts[vc]);
        }
    }
    const bool vc2 = rx[2] > 0 || tx[2] > 0;
    const StreamPlacementInputs placement{
        .max_sender_counts = tx,
        .max_receiver_counts = rx,
        .vc2_present = vc2,
        .tensix_relay_present = false,
        .vc2_forwards = vc2_forwards && tx[2] > 0,
        .vc2_forwarding_by_role = by_role};
    const CreditTransportPlan plan{.vc0_uses_counters = true, .vc1_uses_counters = true, .vc2_uses_counters = vc2};
    return std::make_shared<StreamAssignment>(make_stream_assignment(stream_requirements(placement, plan)));
}

// A host RDMA injection channel beside every router's VC0 worker except `skip` (the feature branch's graph has none;
// the integration adds one per router, keyed InjectionEndpoint::HostRdma)
ChannelInventory with_host_rdma(ChannelInventory inv, const std::set<RouterKey>& skip) {
    ChannelIndex next = 0;
    for (const auto& f : inv.channels) {
        next = std::max(next, f.channel + 1);
    }
    std::vector<ChannelFacts> added;
    for (const auto& f : inv.channels) {
        if (f.key.role == ChannelRole::Injection && f.key.endpoint == InjectionEndpoint::Worker && f.key.vc == 0 &&
            !skip.contains(f.key.router)) {
            auto host = f;
            host.key.endpoint = InjectionEndpoint::HostRdma;
            host.channel = next++;
            added.push_back(std::move(host));
        }
    }
    inv.channels.insert(inv.channels.end(), added.begin(), added.end());
    std::sort(inv.channels.begin(), inv.channels.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    inv.index.clear();
    for (size_t i = 0; i < inv.channels.size(); ++i) {
        inv.index.emplace(inv.channels[i].key, i);
    }
    return inv;
}

struct LinkCase {
    std::string name;
    ChannelInventory inv;
    bool is_2d = true;
    bool vc2_forwards = false;
};

std::vector<LinkCase> link_cases() {
    std::vector<LinkCase> out;
    const auto galaxy = [&](const std::string& name, const WiringOptions& o, bool is_2d) {
        const auto l = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), o);
        out.push_back({name, build_inventory(l.graph, inventory_options(o)), is_2d, false});
    };
    galaxy("galaxy 2D", k2D, true);
    galaxy("galaxy 2D + VC2", WiringOptions{.topology = Topology::Mesh, .vc_config = vc2_only()}, true);
    galaxy("galaxy torus", WiringOptions{.topology = Topology::Torus}, true);
    galaxy("galaxy 1D", k1D, false);
    {
        const auto l = lower_mesh_graph(dual_2x4(/*z=*/true), kInterMesh);
        out.push_back({"inter-mesh", build_inventory(l.graph, inventory_options(kInterMesh)), true, false});
    }
    for (const auto& [name, up, vc1] :
         {std::make_tuple("down plane", std::vector<bool>{true, false}, false),
          std::make_tuple("relay owner", std::vector<bool>{true, true, true}, true),
          std::make_tuple("two aux", std::vector<bool>{true, true, true, true}, true)}) {
        const auto l = lower_with_perimeter(chip0_north(up), vc1);
        out.push_back({name, build_inventory(l.graph, inventory_options(perimeter_options(l.ports, vc1))), true, true});
    }
    return out;
}

const LinkCase& link_case(const std::vector<LinkCase>& cases, const std::string& name) {
    for (const auto& c : cases) {
        if (c.name == name) {
            return c;
        }
    }
    throw std::runtime_error("no link case " + name);
}

// A two-mesh domain (dual 2x4 joined by Z: VC1 between the meshes, VC2 domain-routed). `exit`: chip 5 of mesh 0 (N, E,
// W and Z) also has two inter-domain links on its free side (S), so its E and W routers forward VC2 from S, N, Z and
// the opposite side: routers with four VC2 forwarders, as a Galaxy's exit chips have
std::pair<Lowered, WiringOptions> two_mesh_domain(bool exit) {
    const auto mesh_graph = dual_2x4(/*z=*/true);
    auto ports = ports_from_mesh_graph(mesh_graph, {});
    if (exit) {
        const auto open = ports_from_perimeter(
            perimeter_ports({unused(5, 200, 300), unused(5, 201, 300)}, ports, mesh_graph, Topology::Mesh), ports);
        ports.insert(ports.end(), open.begin(), open.end());
    }
    auto vc_config = vc2_only();
    vc_config.vc2_forwards = true;
    vc_config.requires_vc1 = true;
    const WiringOptions options{
        .topology = Topology::Mesh,
        .vc_config = vc_config,
        .vc2_directions = vc2_directions(ports, make_inter_domain_mesh(mesh_graph))};
    std::shared_ptr<WiringRules> rules = stock_wiring_rules(ports, options);
    auto graph = lower_to_logical(ports, *rules);
    validate(graph, *rules, ValidationLimits{});
    return {Lowered{std::move(ports), std::move(graph), std::move(rules)}, options};
}

bool vc2_worker(const ChannelKey& k) {
    return k.vc == 2 && k.role == ChannelRole::Injection && k.endpoint == InjectionEndpoint::Worker;
}

// Every router's layout, each channel checked against where it was placed, and no register serving two of a router's
// channels
std::map<RouterKey, RouterChannelLayout> layouts_of(const std::string& name, const ChannelInventory& inv, bool is_2d) {
    const auto placed = place_all(inv, kSmallBudget, is_2d);
    const auto table = stream_table(inv, /*vc2_forwards=*/true, /*by_role=*/true);
    std::map<RouterKey, RouterChannelLayout> out;
    for (const auto& [router, p] : placed) {
        const auto where = name + ": " + to_string(router);
        const auto& layout = out.emplace(router, to_channel_layout(p, inv, *table)).first->second;
        std::set<uint32_t> registers;
        size_t channels = 0;
        for (const auto& c : p.channels) {
            const bool sender = c.bank == PlacedChannel::Bank::Sender;
            const auto& got = sender                                      ? layout.senders[c.vc].at(c.index)
                              : c.bank == PlacedChannel::Bank::LocalQueue ? layout.receivers[0].at(0)
                                                                          : layout.receivers[c.vc].at(0);
            EXPECT_EQ(std::make_pair(got.base_address, got.num_slots), std::make_pair(c.base, c.slots))
                << where << " " << to_string(c.key);
            EXPECT_TRUE(registers.insert(got.credit_register).second) << where << " " << to_string(c.key);
            if (vc2_worker(c.key)) {
                EXPECT_EQ(got.credit_register, StreamRegAssignments::IncrementOnWrite::vc2_sender_free_slots_stream_id);
            } else {
                EXPECT_LT(got.credit_register, 30u) << where << " " << to_string(c.key) << " on a pinned register";
            }
            ++channels;
        }
        size_t laid_out = 0;
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            laid_out += layout.senders[vc].size() + layout.receivers[vc].size();
        }
        EXPECT_EQ(laid_out, channels) << where;
    }
    return out;
}

TEST(FabricChannelLayout, EveryChannelHasItsPlaceAndARegisterOfItsOwn) {
    for (const auto& c : link_cases()) {
        EXPECT_FALSE(layouts_of(c.name, c.inv, c.is_2d).empty()) << c.name;
    }
}

// The sender takes the far receiver's register from its layout, and its own table must name the same one: both ends of
// every link agree on it.
TEST(FabricChannelLayout, AReceiversRegisterIsTheSameOnEveryRouter) {
    size_t shared = 0;
    for (const auto& c : link_cases()) {
        std::map<uint32_t, uint32_t> register_of_vc;
        for (const auto& [router, layout] : layouts_of(c.name, c.inv, c.is_2d)) {
            const bool has_queue = c.inv.queues.contains(router);
            for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
                if (layout.receivers[vc].empty() || (vc == 0 && has_queue)) {
                    continue;
                }
                const uint32_t reg = layout.receivers[vc][0].credit_register;
                EXPECT_EQ(register_of_vc.emplace(vc, reg).first->second, reg) << c.name << " " << to_string(router);
            }
        }
        shared += register_of_vc.size();
    }
    EXPECT_GT(shared, link_cases().size()) << "some fixtures receive on more than one VC";
}

// A receive relay's queue is its router's VC0 receiver, on VC0's register: the router has no VC0 receiver of its own,
// and its VC2 receiver keeps VC2's.
TEST(FabricChannelLayout, AQueueRunsAsTheVc0Receiver) {
    const auto cases = link_cases();
    const auto& c = link_case(cases, "relay owner");
    const auto layouts = layouts_of(c.name, c.inv, true);
    const auto& owner = layouts.at(kRelayOwner);
    const auto placed = place_all(c.inv).at(kRelayOwner);
    const auto* queue = placed_key(placed, c.inv.queues.at(kRelayOwner).at(0));
    ASSERT_NE(queue, nullptr);
    ASSERT_EQ(owner.receivers[0].size(), 1u);
    EXPECT_EQ(owner.receivers[0][0].base_address, queue->base);
    const auto table = stream_table(c.inv, true, true);
    EXPECT_EQ(owner.receivers[0][0].credit_register, table->id(StreamRole::RECEIVER_PKTS_SENT, 0, 0));
    ASSERT_EQ(owner.receivers[2].size(), 1u);
    EXPECT_NE(owner.receivers[2][0].credit_register, owner.receivers[0][0].credit_register);
}

TEST(FabricChannelLayout, ASecondVc0ReceiverIsRefused) {
    const auto cases = link_cases();
    const auto& c = link_case(cases, "relay owner");
    const auto table = stream_table(c.inv, true, true);
    auto placed = place_all(c.inv).at(kRelayOwner);
    EXPECT_NO_THROW(to_channel_layout(placed, c.inv, *table));
    const auto queue = std::find_if(placed.channels.begin(), placed.channels.end(), [](const auto& x) {
        return x.bank == PlacedChannel::Bank::LocalQueue;
    });
    ASSERT_NE(queue, placed.channels.end());
    placed.channels.push_back(*queue);
    EXPECT_THAT(
        [&] { to_channel_layout(placed, c.inv, *table); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("is a second VC0 receiver")));
}

// The worker and host RDMA are named, not assumed at a position; a router without one says so.
TEST(FabricChannelLayout, TheWorkerAndHostRdmaAreNamed) {
    const auto lowered = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    const RouterKey no_rdma{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::E}, 0};
    const auto inv = with_host_rdma(build_inventory(lowered.graph, inventory_options(k2D)), {no_rdma});
    const auto placed = place_all(inv);
    for (const auto& [router, layout] : layouts_of("host RDMA", inv, true)) {
        ASSERT_TRUE(layout.worker_sender.has_value()) << to_string(router);
        EXPECT_EQ(layout.host_rdma_sender.has_value(), router != no_rdma) << to_string(router);
        for (const auto& c : placed.at(router).channels) {
            if (c.key.role != ChannelRole::Injection) {
                continue;
            }
            const auto named =
                c.key.endpoint == InjectionEndpoint::Worker ? layout.worker_sender : layout.host_rdma_sender;
            EXPECT_EQ(named, c.index) << to_string(c.key);
        }
    }
}

// Every router with four VC2 forwarding senders has four registers for them; the stock table, which counts one VC2
// sender as the worker, has only three and is refused.
TEST(FabricChannelLayout, FourVc2ForwardersGetFourRegisters) {
    const auto [lowered, options] = two_mesh_domain(/*exit=*/true);
    const auto inv = build_inventory(lowered.graph, inventory_options(options));
    layouts_of("two-mesh domain", inv, true);  // a register of its own for every channel
    const auto stock = stream_table(inv, true, /*by_role=*/false);
    size_t with_four = 0;
    for (const auto& [router, placed] : place_all(inv)) {
        const auto forwarders = std::count_if(placed.channels.begin(), placed.channels.end(), [](const auto& c) {
            return c.vc == 2 && c.bank == PlacedChannel::Bank::Sender && !vc2_worker(c.key);
        });
        if (forwarders == 4) {
            ++with_four;
            const auto& router_channels = placed;
            EXPECT_THAT(
                [&] { to_channel_layout(router_channels, inv, *stock); },
                ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("has no stream register")))
                << to_string(router);
        }
    }
    EXPECT_GT(with_four, 0u);
}

TEST(FabricChannelLayout, OneRuleForTheStreamTableAndTheWirePositions) {
    // B3: VC0 keeps position 0 even without a receiver; VC2 sits past VC1's
    using P = std::array<std::optional<uint32_t>, builder_config::MAX_NUM_VCS>;
    EXPECT_EQ(receiver_channels_by_vc({true, true, true}), (P{0, 1, 2}));
    EXPECT_EQ(receiver_channels_by_vc({true, false, true}), (P{0, std::nullopt, 1}));
    EXPECT_EQ(receiver_channels_by_vc({false, false, true}), (P{std::nullopt, std::nullopt, 1}));
    EXPECT_EQ(receiver_channels_by_vc({false, true, true}), (P{std::nullopt, 1, 2}));
    // the stream table assigns exactly those channels, in the same order as before the rule moved
    for (const auto& has : {std::array<uint32_t, 3>{1, 1, 1}, {1, 0, 1}, {0, 0, 1}, {1, 1, 0}, {1, 0, 0}}) {
        const StreamPlacementInputs placement{
            .max_sender_counts = {4, has[1] ? 3u : 0u, has[2] ? 1u : 0u},
            .max_receiver_counts = has,
            .vc2_present = has[2] > 0,
            .tensix_relay_present = false};
        const auto table = make_stream_assignment(stream_requirements(
            placement,
            CreditTransportPlan{
                .vc0_uses_counters = true, .vc1_uses_counters = true, .vc2_uses_counters = has[2] > 0}));
        const auto channels = receiver_channels_by_vc({has[0] > 0, has[1] > 0, has[2] > 0});
        for (uint32_t c = 0; c < 3; ++c) {
            const bool named =
                std::find(channels.begin(), channels.end(), std::optional<uint32_t>{c}) != channels.end();
            EXPECT_EQ(table.has(StreamRole::RECEIVER_PKTS_SENT, c, 0), named)
                << has[0] << has[1] << has[2] << " channel " << c;
        }
    }
}

}  // namespace
}  // namespace tt::tt_fabric::graph
