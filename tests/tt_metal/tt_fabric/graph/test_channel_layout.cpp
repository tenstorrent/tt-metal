// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Where a router's channels go in its buffer region, and their registers (graph/channel_layout.hpp).

#include "graph_test_support.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/graph/router_limits.hpp"

namespace tt::tt_fabric::graph {
namespace {

// A mesh's stream table, from the most channels a router has on each VC
// (FabricBuilderContext::compute_stream_assignment)
std::shared_ptr<StreamAssignment> stream_table(const ChannelInventory& inv, bool vc2_forwarding_by_role = true) {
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
        .vc2_forwards = tx[2] > 0,
        .vc2_forwarding_by_role = vc2_forwarding_by_role};
    const CreditTransportPlan plan{.vc0_uses_counters = true, .vc1_uses_counters = true, .vc2_uses_counters = vc2};
    return std::make_shared<StreamAssignment>(make_stream_assignment(stream_requirements(placement, plan)));
}

struct LinkCase {
    std::string name;
    ChannelInventory inv;
    bool is_2d = true;
};

std::vector<LinkCase> link_cases() {
    std::vector<LinkCase> out;
    const auto galaxy = [&](const std::string& name, const WiringOptions& o, bool is_2d) {
        const auto l = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), o);
        out.push_back({name, build_inventory(l.graph, inventory_options(o)), is_2d});
    };
    galaxy("galaxy 2D", k2D, true);
    galaxy("galaxy 2D + VC2", WiringOptions{.topology = Topology::Mesh, .vc_config = vc2_only()}, true);
    galaxy("galaxy torus", WiringOptions{.topology = Topology::Torus}, true);
    galaxy("galaxy 1D", k1D, false);
    {
        const auto l = lower_mesh_graph(dual_2x4(/*z=*/true), kInterMesh);
        out.push_back({"inter-mesh", build_inventory(l.graph, inventory_options(kInterMesh))});
    }
    for (const auto& [name, up, vc1] :
         {std::make_tuple("down plane", std::vector<bool>{true, false}, false),
          std::make_tuple("relay owner", std::vector<bool>{true, true, true}, true),
          std::make_tuple("two aux", std::vector<bool>{true, true, true, true}, true)}) {
        const auto l = lower_with_perimeter(chip0_north(up), vc1);
        out.push_back({name, perimeter_inventory(l.graph)});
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

// A two-mesh domain (dual 2x4 joined by Z: VC1 between the meshes, VC2 domain-routed). Chip 5 of mesh 0 (N, E, W and Z)
// also has two inter-domain links on its free side (S), so its E and W routers forward VC2 from S, N, Z and the
// opposite side: routers with four VC2 forwarders, as a Galaxy's exit chips have
Lowered two_mesh_domain_with_exit() {
    const auto mesh_graph = dual_2x4(/*z=*/true);
    auto ports = ports_from_mesh_graph(mesh_graph, {});
    const auto open = ports_from_perimeter(
        perimeter_ports({unused(5, 200, 300), unused(5, 201, 300)}, ports, mesh_graph, Topology::Mesh), ports);
    ports.insert(ports.end(), open.begin(), open.end());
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
    return Lowered{std::move(ports), std::move(graph), std::move(rules)};
}

bool vc2_worker(const ChannelKey& k) {
    return k.vc == 2 && k.role == ChannelRole::Injection && k.endpoint == InjectionEndpoint::Worker;
}

bool is_sender(const ChannelKey& k) { return k.role != ChannelRole::Receiver && k.role != ChannelRole::ReceiveRelay; }

std::map<RouterKey, RouterAllocation> allocations_of(const ChannelInventory& inv, bool is_2d = true) {
    return allocate_routers(inv, depth_needs(inv, targets_for(is_2d)), kSmallBudget.slots());
}

// Every router laid out, its channels checked: the senders and then the receivers packed from the region's start in the
// allocation's order, each with its slots and a register no other of the router's has
std::map<RouterKey, SizedRouter> layouts_of(const std::string& name, const ChannelInventory& inv, bool is_2d = true) {
    const auto table = stream_table(inv);
    std::map<RouterKey, SizedRouter> out;
    for (const auto& [router, allocation] : allocations_of(inv, is_2d)) {
        const auto& sized = out.emplace(router, lay_out(allocation, inv.wire, kSmallBudget, *table)).first->second;
        const auto& layout = sized.layout;
        uint32_t base = kSmallBudget.buffer_base;
        std::set<uint32_t> registers;
        const auto check = [&](const AllocatedChannel& c, const RouterChannelLayout::Channel& got) {
            const auto where = name + ": " + to_string(c.key);
            EXPECT_EQ(got.base_address, base) << where;
            EXPECT_EQ(got.num_slots, c.slots) << where;
            EXPECT_TRUE(registers.insert(got.credit_register).second) << where;
            if (vc2_worker(c.key)) {
                EXPECT_EQ(got.credit_register, StreamRegAssignments::IncrementOnWrite::vc2_sender_free_slots_stream_id);
            } else {
                EXPECT_LT(got.credit_register, 30u) << where << " on a pinned register";
            }
            base += c.slots * kSmallBudget.slot_bytes;
        };
        std::array<uint32_t, builder_config::MAX_NUM_VCS> senders{};
        for (const auto& c : allocation.channels) {
            if (is_sender(c.key)) {
                const uint32_t index = senders[c.key.vc]++;
                EXPECT_EQ(sized.sender_index.at(c.key), index) << name << ": " << to_string(c.key);
                check(c, layout.senders[c.key.vc].at(index));
            }
        }
        for (const auto& c : allocation.channels) {
            if (!is_sender(c.key)) {
                check(c, layout.receivers[c.key.role == ChannelRole::ReceiveRelay ? 0 : c.key.vc].at(0));
            }
        }
        size_t laid_out = 0;
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            laid_out += layout.senders[vc].size() + layout.receivers[vc].size();
        }
        EXPECT_EQ(laid_out, allocation.channels.size()) << name << ": " << to_string(router);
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
        for (const auto& [router, sized] : layouts_of(c.name, c.inv, c.is_2d)) {
            const auto& layout = sized.layout;
            const bool has_queue = !receive_relays_on(c.inv, router).empty();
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
    const auto owner = layouts_of(c.name, c.inv).at(kRelayOwner).layout;
    ASSERT_EQ(receive_relays_on(c.inv, kRelayOwner).size(), 1u);
    ASSERT_EQ(owner.receivers[0].size(), 1u);
    ASSERT_EQ(owner.receivers[2].size(), 1u);
    EXPECT_GT(owner.receivers[0][0].base_address, owner.receivers[2][0].base_address) << "the queue goes last";
    EXPECT_EQ(owner.receivers[0][0].credit_register, stream_table(c.inv)->id(StreamRole::RECEIVER_PKTS_SENT, 0, 0));
    EXPECT_NE(owner.receivers[2][0].credit_register, owner.receivers[0][0].credit_register);
}

// A router the device can't hold is refused, naming the channel.
TEST(FabricChannelLayout, WhatTheDeviceCantHoldIsRefused) {
    static_assert(kRegionAlignment == FabricEriscDatamoverConfig::buffer_alignment);
    const auto cases = link_cases();
    const auto& c = link_case(cases, "relay owner");
    const auto table = stream_table(c.inv);
    const auto refused = [&](const std::function<void(RouterAllocation&, RouterBudget&)>& edit,
                             const std::string& why) {
        auto allocation = allocations_of(c.inv).at(kRelayOwner);
        auto budget = kSmallBudget;
        edit(allocation, budget);
        EXPECT_THAT(
            [&] { lay_out(allocation, c.inv.wire, budget, *table); },
            ::testing::ThrowsMessage<std::runtime_error>(HasSubstr(why)));
    };
    refused([](auto&, auto& budget) { budget.buffer_base += 16; }, "is not 32 B aligned");
    refused([](auto&, auto& budget) { budget.slot_bytes += 8; }, "is not a positive multiple of 16 B");
    refused([](auto& a, auto&) { a.channels[0].slots = 1; }, "has 1 slots, outside [2, 127]");
    refused([](auto& a, auto&) { a.channels[0].slots = 128; }, "has 128 slots, outside [2, 127]");
    refused([](auto& a, auto&) { a.channels.back().slots += 1; }, "is past the end of the buffer region");
    // the last slot's address must fit 16 bits in units of 16 B: a region reaching past 1 MiB
    refused([](auto&, auto& budget) { budget = budget_of(4352, 81, 0xF0000); }, "does not fit 16 bits");
    refused(
        [](auto& a, auto&) {
            const auto queue = std::find_if(a.channels.begin(), a.channels.end(), [](const auto& x) {
                return x.key.role == ChannelRole::ReceiveRelay;
            });
            ASSERT_NE(queue, a.channels.end());
            a.channels.insert(queue, AllocatedChannel{*queue});
        },
        "is a second VC0 receiver");
}

// A router whose link is down only sends (to the live router it relays through): nothing arrives, so it has no
// receiver.
TEST(FabricChannelLayout, ARouterWithADownLinkHasNoReceiver) {
    const auto cases = link_cases();
    const RouterKey down{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 1};
    const auto layout = layouts_of("down plane", link_case(cases, "down plane").inv).at(down).layout;
    for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        EXPECT_TRUE(layout.receivers[vc].empty()) << "VC" << vc;
    }
    EXPECT_FALSE(layout.senders[0].empty());
}

// A perimeter router's VC1 receiver, which nothing can reach, has no slots; its VC1 senders do, and its VC2 receiver
// keeps the register past VC1's.
TEST(FabricChannelLayout, APerimeterVc1ReceiverHoldsNoSlots) {
    const auto inv = perimeter_inventory(lower_with_perimeter(chip0_north({true, true}), /*with_vc1=*/true).graph);
    const auto layouts = layouts_of("VC1", inv);
    for (const uint32_t plane : {0u, 1u}) {
        const RouterKey router{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, plane};
        const auto& layout = layouts.at(router).layout;
        EXPECT_TRUE(layout.receivers[1].empty());
        EXPECT_FALSE(layout.senders[1].empty());
        ASSERT_EQ(layout.receivers[2].size(), 1u);
        EXPECT_EQ(layout.receivers[2][0].credit_register, stream_table(inv)->id(StreamRole::RECEIVER_PKTS_SENT, 2, 0));
    }
}

// The worker and host RDMA are named, not assumed at a position; a router without one says so. The router that relays
// for the down link has no host RDMA channel.
TEST(FabricChannelLayout, TheWorkerAndHostRdmaAreNamed) {
    const auto lowered = lower_with_perimeter(
        chip0_north({true, false}),
        /*with_vc1=*/false,
        /*domain_planes=*/std::numeric_limits<uint32_t>::max(),
        /*down_past_chip_planes=*/false,
        /*host_rdma=*/true);
    const auto inv = perimeter_inventory(lowered.graph);
    size_t with_host_rdma = 0;
    size_t without = 0;
    for (const auto& [router, sized] : layouts_of("host RDMA", inv)) {
        const auto& layout = sized.layout;
        std::optional<uint32_t> worker;
        std::optional<uint32_t> host_rdma;
        for (const auto& [key, index] : sized.sender_index) {
            if (key.role == ChannelRole::Injection && key.vc == 0) {
                (key.endpoint == InjectionEndpoint::Worker ? worker : host_rdma) = index;
            }
        }
        EXPECT_TRUE(worker.has_value()) << to_string(router);
        EXPECT_EQ(layout.worker_sender, worker) << to_string(router);
        EXPECT_EQ(layout.host_rdma_sender, host_rdma) << to_string(router);
        ++(host_rdma.has_value() ? with_host_rdma : without);
    }
    EXPECT_GT(with_host_rdma, 0u);
    EXPECT_GT(without, 0u);
}

// Every router with four VC2 forwarding senders has four registers for them; the stock table, which counts one VC2
// sender as the worker, has only three and is refused.
TEST(FabricChannelLayout, FourVc2ForwardersGetFourRegisters) {
    const auto inv = perimeter_inventory(two_mesh_domain_with_exit().graph);
    layouts_of("two-mesh domain", inv);  // a register of its own for every channel
    const auto stock = stream_table(inv, /*vc2_forwarding_by_role=*/false);
    size_t with_four = 0;
    for (const auto& [router, allocation] : allocations_of(inv)) {
        const auto forwarders =
            std::count_if(allocation.channels.begin(), allocation.channels.end(), [](const auto& c) {
                return c.key.vc == 2 && is_sender(c.key) && !vc2_worker(c.key);
            });
        if (forwarders == 4) {
            ++with_four;
            const auto& four = allocation;
            EXPECT_THAT(
                [&] { lay_out(four, inv.wire, kSmallBudget, *stock); },
                ::testing::ThrowsMessage<std::runtime_error>(HasSubstr("has no stream register")))
                << to_string(router);
        }
    }
    EXPECT_GT(with_four, 0u);
}

TEST(FabricChannelLayout, OneRuleForTheStreamTableAndTheWirePositions) {
    // VC0 keeps position 0 even without a receiver; VC2 sits past VC1's
    using P = std::array<std::optional<uint32_t>, builder_config::MAX_NUM_VCS>;
    EXPECT_EQ(receiver_channels_by_vc({true, true, true}), (P{0, 1, 2}));
    EXPECT_EQ(receiver_channels_by_vc({true, false, true}), (P{0, std::nullopt, 1}));
    EXPECT_EQ(receiver_channels_by_vc({false, false, true}), (P{std::nullopt, std::nullopt, 1}));
    EXPECT_EQ(receiver_channels_by_vc({false, true, true}), (P{std::nullopt, 1, 2}));
    // the stream table assigns exactly those channels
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
