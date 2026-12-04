// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "manifest_test_facts.hpp"

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe_chip.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_type_registry.hpp"

namespace tt::tt_fabric::manifest {
namespace {

content::L1 multi_sampled_as(content::L1 region, MultiSampleRole role) {
    region.multi_sampled = role;
    return region;
}

// A router's credit counter arrays from `address`, each two words long: one per sender channel of the routers here.
L1CreditCounters make_credit_counters(uint32_t address, bool active) {
    L1CreditCounters counters;
    for (const CreditCounterArray array : enchantum::values<CreditCounterArray>) {
        content::L1& region = counters.get(array);
        region = register_l1_region<uint32_t>(address + 0x8 * static_cast<uint32_t>(array), 2);
        region.active = active;
    }
    return counters;
}

// The areas every architecture has, marked as describe marks them; the rest are null, as on Wormhole.
ArchAreas make_arch_areas() {
    ArchAreas areas;
    areas.get(ArchArea::HEARTBEAT) = multi_sampled_as(word_at(0x1f80), MultiSampleRole::LOOP_HEARTBEAT);
    areas.get(ArchArea::FABRIC_TELEMETRY) =
        multi_sampled_as(register_l1_region<FabricTelemetry>(0x3000), MultiSampleRole::FABRIC_TELEMETRY);
    areas.get(ArchArea::ROUTING_TABLE) = word_at(0x4000);
    return areas;
}

// C0's Z router, Z0: an intermesh link to M1, in mux mode, with a trimmed receiver, no live downstreams (null) and no
// leftover L1.
Router make_intermesh_router(FabricNodeId peer_node) {
    return Router{
        .key = {{.direction = eth_chan_directions::Z, .routing_plane = 0}},
        .placement = {.eth_chan = 1},
        .link =
            {.edge_capability = EdgeCapability::INTERMESH,
             .peer = RouterRef{.node = peer_node, .key = {.direction = eth_chan_directions::Z}},
             .cross_host = true},
        .shape = {.num_active_eriscs = 1},
        .credit_counters = make_credit_counters(0x100, true),
        .channels =
            {.senders = {{
                 SenderChannel{
                     .serviced_by_eriscs = {0},
                     .producer = TensixMux{},
                     .ring_buffer = ring_buffer_at(0x20000, 4),
                     .fields = {{}}},
                 SenderChannel{
                     .status = ChannelStatus::MUX, .serviced_by_eriscs = {}, .producer = std::nullopt, .fields = {{}}},
             }},
             .receivers = {{ReceiverChannel{
                 .status = ChannelStatus::TRIMMED,
                 .serviced_by_eriscs = {},
                 .forwards_on_vc = {std::nullopt},
                 .peer_receiver_slots = {{}},
                 .fields = {{}}}}}},
        .intra_chip_downstream_edges = {{}},
        .live_downstreams = std::nullopt,
        .fields = {{}},
        .eriscs = {Erisc{.processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .physical_erisc = 0}},
        .leftover_l1 = std::nullopt,
    };
}

}  // namespace

content::L1 word_at(uint32_t address) { return register_l1_region<uint32_t>(address); }

content::L1 ring_buffer_at(uint32_t address, uint32_t num_slots) {
    return register_l1_region<LowLatencyPacketHeaderT<0>>(address, num_slots, 0x1000);
}

content::StreamReg stream_reg_at(uint32_t stream_id, uint32_t address, StreamRegisterRole role) {
    return content::StreamReg{
        .stream_id = stream_id,
        .address = address,
        .role = role,
        .read_mask = stream_count_mask,
        .type = std::string(get_manifest_type_name<uint32_t>())};
}

ManifestFacts make_facts() {
    const FabricNodeId local_node{MeshId{0}, 0};
    const FabricNodeId remote_node{MeshId{0}, 1};

    Router router{
        .key = {{.direction = eth_chan_directions::EAST, .routing_plane = 0}},
        .placement = {.eth_chan = 0},
        .link = {.peer = RouterRef{.node = remote_node, .key = {.direction = eth_chan_directions::WEST}}},
        .shape = {.num_active_eriscs = 1},
        // VC0 takes its credits through stream registers here, so nothing writes the counters.
        .credit_counters = make_credit_counters(0x100, false),
        .channels =
            {.senders = {{SenderChannel{
                 .serviced_by_eriscs = {0},
                 .producer = Worker{},
                 .fields = {{}},
             }}},
             .receivers = {{ReceiverChannel{
                 .serviced_by_eriscs = {0}, .forwards_on_vc = {0}, .peer_receiver_slots = {{}}, .fields = {{}}}}}},
        .intra_chip_downstream_edges = {{}},
        // An L1 region, a stream register nothing writes (no ERISC context switches), an enum, and a diagnostic buffer
        // the builder didn't allocate (perf_telemetry, left null).
        .fields = {{RouterFields{
            .edm_status = L1At<EDMStatus>{register_l1_region<EDMStatus>(0x200)},
            .retrain_sync =
                [] {
                    StreamReg<CoordinatedEriscContextSwitchState> sync{content::StreamReg{
                        .stream_id = 30,
                        .address = 0xffb5e000,
                        .role = ScratchRole::ETH_RETRAIN_LINK_SYNC,
                        .read_mask = 0xFFFFFFFF,
                        .type = std::string(get_manifest_type_name<CoordinatedEriscContextSwitchState>())}};
                    sync.active = false;
                    return sync;
                }(),
            .my_direction = eth_chan_directions::EAST,
        }}},
        .eriscs = {Erisc{.processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .physical_erisc = 0}},
        .leftover_l1 = std::nullopt,
    };

    Chip local_chip{
        .chip_id = {local_node.chip_id},
        .mesh_coord = {0, 0},
        .local =
            LocalChip{
                .physical_chip_id = 0,
                .asic_id = {0x1234},
                .local_sync =
                    LocalSync{
                        .master = RouterRef{.node = local_node, .key = {.direction = eth_chan_directions::EAST}},
                        .num_routers = 1,
                        .router_channels_mask = 1},
                .routers = {router},
            },
    };
    Chip remote_chip{.chip_id = {remote_node.chip_id}, .mesh_coord = {0, 1}, .host_rank = 1};

    return ManifestFacts{
        // The reader reads only what this build wrote.
        .run = {.build = visualizer::get_build_identity()},
        .fabric =
            {.config = {.fabric_config = FabricConfig::FABRIC_1D},
             .packet_header = std::string(get_manifest_type_name<LowLatencyPacketHeaderT<0>>()),
             .packet_header_size_bytes = sizeof(LowLatencyPacketHeaderT<0>),
             .channel_buffer_size_bytes = 0x1000,
             .routing_1d_extension_words = 0,
             .host_clears = {{.address = 0x100, .size_bytes = 4}}},
        .arch =
            {.name = tt::ARCH::WORMHOLE_B0,
             .l1_areas = make_arch_areas(),
             .core_registers =
                 {.soft_reset = {.address = 0x1, .reset_masks = {0x800}},
                  .wall_clock_low = {.address = 0x2},
                  .wall_clock_high = {.address = 0x3}}},
        .meshes = {Mesh{
            .mesh_id = {MeshId{0}},
            .shape = {1, 2},
            .torus = MeshTorus{},
            .express_routing = false,
            .credit_transport = KeyedList<VcCreditTransport>{{.vc = {0}}},
            .chips = {local_chip, remote_chip},
        }},
    };
}

ManifestFacts make_facts_with_every_part() {
    auto facts = make_facts();
    facts.run.subcontext = Subcontext{.id = 1, .rank = 0, .size = 2};
    facts.fabric.routing_2d_route_buffer_size = 32;
    facts.fabric.intermesh_vc =
        IntermeshVc{.mode = IntermeshVCMode::FULL_MESH, .requires_vc1 = true, .requires_vc2 = false};

    facts.arch.name = tt::ARCH::BLACKHOLE;
    facts.arch.core_registers.soft_reset.reset_masks.push_back(0x1000);
    facts.arch.l1_areas.get(ArchArea::ETH_FW_MAILBOX) = word_at(0x7d000);
    facts.arch.l1_areas.get(ArchArea::BASE_FW_PORT_STATUS) = word_at(0x7d010);
    facts.arch.l1_areas.get(ArchArea::BASE_FW_TRAIN_STATUS) = word_at(0x7d014);
    facts.arch.l1_areas.get(ArchArea::BASE_FW_RETRAIN_COUNT) = word_at(0x7d018);
    facts.arch.l1_areas.get(ArchArea::BASE_FW_RX_LINK_UP) = word_at(0x7d01c);
    facts.arch.l1_areas.get(ArchArea::BASE_FW_POSTCODE) = word_at(0x7d020);

    auto& mesh = facts.meshes.at(0);
    mesh.torus = MeshTorus{.y = true, .x = true};
    mesh.credit_transport->push_back(VcCreditTransport{.vc = {1}, .backing = CreditBacking::L1_COUNTER});

    const FabricNodeId other_mesh_node{MeshId{1}, 0};
    const FabricNodeId node = get_fabric_node_id(mesh, mesh.chips.at(0));
    auto& chip = *mesh.chips.at(0).local;
    chip.z_port_role = ZPortRole::INTERMESH_BOUNDARY;
    chip.local_sync->num_routers = 2;
    chip.local_sync->router_channels_mask = 0b11;
    chip.routers.push_back(make_intermesh_router(other_mesh_node));
    const RouterRef e0{.node = node, .key = {.direction = eth_chan_directions::EAST}};
    const RouterRef z0{.node = node, .key = {.direction = eth_chan_directions::Z}};

    auto& router = get_router(facts, e0);
    // VC1 takes its credits through the counters, so the router writes them.
    for (content::L1& counters : router.credit_counters.entries) {
        counters.active = true;
    }
    router.shape = {.num_active_eriscs = 1};

    // Z0 feeds this channel (its edge, below), so the local worker doesn't.
    auto& sender = router.channels.senders.at(0).at(0);
    sender.producer.reset();
    sender.ring_buffer = ring_buffer_at(0x10000, 8);
    // Every kind of member: flags, a number, an enum, L1 regions, a stream register, and a region the builder didn't
    // allocate (buffer_index_sem, on a channel whose producer keeps no cursor).
    sender.fields.at(0) = SenderChannelFields{
        .first_level_ack = true,
        .is_injection_channel = true,
        .free_slots = StreamReg<uint32_t>{stream_reg_at(22, 0xffb58000, StreamRole::SENDER_FREE_SLOTS)},
        .producer_credit_return_noc = 1,
        .producer_credit_return_cmd_buf = FabricEriscDatamoverConfig::NocCmdBuf::WR_REG_CMD_BUF,
        .connection =
            L1At<connection_interface::ConnectionValue>{
                register_l1_region<connection_interface::ConnectionValue>(0x9000)},
        .conn_info = L1At<EDMChannelWorkerLocationInfo>{register_l1_region<EDMChannelWorkerLocationInfo>(0x9040)},
        .buffer_index_sem = std::nullopt,
        .static_connection = false,
        .live_check_skip = true,
    };
    router.channels.senders.resize(2);
    router.channels.senders.at(1).push_back(SenderChannel{
        .status = ChannelStatus::VC_NOT_SERVICED, .serviced_by_eriscs = {}, .producer = std::nullopt, .fields = {{}}});

    auto& receiver = router.channels.receivers.at(0).at(0);
    receiver.ring_buffer = ring_buffer_at(0x18000, 8);
    // The peer's VC0 receiver, where E0's VC0 sender writes over Ethernet.
    receiver.peer_receiver_slots.at(0) = PeerReceiverSlots{.base_address = 0x18000, .num_slots = 8};
    // A 2D router's receiver: its gated intermesh_ingress is fed.
    receiver.fields.at(0) = ReceiverChannelFields{
        .forwarding_disabled = false,
        .intermesh_ingress = false,
        .forward_noc = 1,
        .forward_data_cmd_buf = FabricEriscDatamoverConfig::NocCmdBuf::WR_CMD_BUF,
        .forward_sync_cmd_buf = FabricEriscDatamoverConfig::NocCmdBuf::AT_CMD_BUF,
        .downstream_sender_num_slots = 8,
        .local_write_noc = 0,
        .local_write_cmd_buf = FabricEriscDatamoverConfig::NocCmdBuf::WR_CMD_BUF,
        .pkts_sent = StreamReg<uint32_t>{stream_reg_at(23, 0xffb5c000, StreamRole::RECEIVER_PKTS_SENT)},
        .completion_group_size = 4,
        .num_trids = 4,
        .trid_start = 0,
    };
    router.channels.receivers.resize(2);
    router.channels.receivers.at(1).push_back(ReceiverChannel{
        .serviced_by_eriscs = {1},
        .forwards_on_vc = {std::nullopt},
        .ring_buffer = ring_buffer_at(0x1c000, 4),
        .peer_receiver_slots = {{}},
        .fields = {{}}});

    // A second ERISC, with its own opt level, which runs only VC1's receiver and forwards it on VC1.
    const uint32_t erisc1 = add_erisc(
        router,
        Erisc{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_1,
            .physical_erisc = 1,
            .opt_level = tt::tt_metal::KernelBuildOptLevel::Os});
    router.channels.receivers.at(1).at(0).forwards_on_vc.at(erisc1) = 1;
    // The two ERISCs' router fields differ: each its own block.
    router.fields.at(erisc1).speedy_vc0 = false;

    // Z0 feeds E0's VC0 sender channel, and E0's VC0 edge ends at Z0's tensix mux.
    add_sibling_edge(facts, z0, {.router = e0, .vc = 0, .channel = 0}, 1);
    add_sibling_edge(facts, e0, {.router = z0, .vc = 0, .channel = 1}, 1, /*through_tensix_mux=*/true).fields.at(0) =
        DownstreamEdgeFields{
            .free_slots = StreamReg<uint32_t>{stream_reg_at(22, 0xffb58000, StreamRole::DOWNSTREAM_FREE_SLOTS)},
            .teardown_sem = L1At<uint32_t>{word_at(0x9200)},
        };
    router.live_downstreams = LiveDownstreams{{{
        {eth_chan_directions::WEST, eth_chan_directions::NORTH, eth_chan_directions::SOUTH, eth_chan_directions::Z},
        {},
    }}};

    router.fields.at(0).speedy_vc0 = true;
    // A sampled register: the router runs two ERISCs now, so the ERISC sync is written.
    router.fields.at(0).erisc_sync = StreamReg<uint32_t>{content::StreamReg{
        .stream_id = 31,
        .address = 0xffb5f000,
        .role = ScratchRole::MULTI_RISC_TEARDOWN_SYNC,
        .read_mask = get_stream_register_read_mask(ScratchRole::MULTI_RISC_TEARDOWN_SYNC),
        .type = std::string(get_manifest_type_name<uint32_t>()),
        .multi_sampled = MultiSampleRole::LOOP_HEARTBEAT}};
    router.leftover_l1 = register_l1_region<std::byte>(0x8000, 0x100, 1);
    router.leftover_l1->active = false;

    facts.meshes.push_back(Mesh{
        .mesh_id = {MeshId{1}},
        .shape = {1, 1},
        .express_routing = true,
        .express_axis = Fabric2DAxis::X,
        .chips = {Chip{.chip_id = {other_mesh_node.chip_id}, .mesh_coord = {0, 0}, .host_rank = 1}},
    });
    return facts;
}

Chip& get_chip(ManifestFacts& facts, std::string_view path) {
    const auto slash = path.find('/');
    if (slash == std::string_view::npos) {
        throw std::invalid_argument(fmt::format("{} is not a chip path, such as M0/C0", path));
    }
    const FabricNodeId node(parse_mesh_key(path.substr(0, slash)), parse_chip_key(path.substr(slash + 1)));
    for (auto& mesh : facts.meshes) {
        for (auto& chip : mesh.chips) {
            if (get_fabric_node_id(mesh, chip) == node) {
                return chip;
            }
        }
    }
    throw std::out_of_range(fmt::format("the facts have no chip {}", path));
}

LocalChip& get_local_chip(ManifestFacts& facts, std::string_view path) {
    Chip& chip = get_chip(facts, path);
    if (!chip.local.has_value()) {
        throw std::out_of_range(fmt::format("the facts' chip {} is remote", path));
    }
    return *chip.local;
}

Router& get_router(ManifestFacts& facts, const RouterRef& router) {
    auto& routers = get_local_chip(facts, chip_path(router.node)).routers;
    const auto found =
        std::ranges::find_if(routers, [&](const Router& candidate) { return candidate.key.value == router.key; });
    if (found == routers.end()) {
        throw std::out_of_range(fmt::format("the facts have no router {}", router_path(router)));
    }
    return *found;
}

Router& get_router(ManifestFacts& facts, std::string_view path) { return get_router(facts, parse_router_path(path)); }

uint32_t add_erisc(Router& router, const Erisc& erisc) {
    const auto id = static_cast<uint32_t>(router.eriscs.size());
    router.eriscs.push_back(erisc);
    router.shape.num_active_eriscs = static_cast<uint32_t>(router.eriscs.size());
    router.fields.emplace_back();
    for (auto& senders : router.channels.senders) {
        for (auto& sender : senders) {
            sender.fields.emplace_back();
        }
    }
    for (auto& receivers : router.channels.receivers) {
        for (auto& receiver : receivers) {
            receiver.forwards_on_vc.emplace_back(std::nullopt);
            receiver.peer_receiver_slots.push_back(
                receiver.peer_receiver_slots.empty() ? PeerReceiverSlots{} : receiver.peer_receiver_slots.front());
            receiver.fields.emplace_back();
        }
    }
    for (auto& edges : router.intra_chip_downstream_edges) {
        for (auto& edge : edges) {
            edge.fields.emplace_back();
        }
    }
    return id;
}

DownstreamEdge& add_sibling_edge(
    ManifestFacts& facts, const RouterRef& from, const SenderChannelRef& to, uint32_t edge, bool through_tensix_mux) {
    Router& source = get_router(facts, from);
    // Every VC the router has, as describe_router gives them.
    source.intra_chip_downstream_edges.resize(source.channels.senders.size());
    auto& edges = source.intra_chip_downstream_edges.at(to.vc);
    // Ordered by edge, as describe_router orders them.
    const auto position =
        std::ranges::upper_bound(edges, edge, {}, [](const DownstreamEdge& other) { return other.number.value; });
    auto& added = *edges.insert(
        position,
        DownstreamEdge{
            .number = {edge},
            .downstream_channel = to,
            .through_tensix_mux = through_tensix_mux,
            .fields = ByErisc<DownstreamEdgeFields>(source.eriscs.size()),
        });
    set_producer_from_edge(get_local_chip(facts, chip_path(from.node)).routers, from, added);
    return added;
}

const nlohmann::ordered_json& router_e0(const nlohmann::ordered_json& manifest) {
    return manifest.at("meshes").at("M0").at("chips").at("C0").at("local").at("routers").at("E0");
}

nlohmann::ordered_json& router_e0(nlohmann::ordered_json& manifest) {
    return manifest.at("meshes").at("M0").at("chips").at("C0").at("local").at("routers").at("E0");
}

void expect_parse_fails_with(const nlohmann::ordered_json& manifest, std::string_view expected) {
    std::string message;
    try {
        parse_manifest_json(manifest);
    } catch (const std::exception& error) {
        message = error.what();
    }
    EXPECT_FALSE(message.empty()) << "expected a failure with: " << expected;
    EXPECT_NE(message.find(expected), std::string::npos) << message;
}

}  // namespace tt::tt_fabric::manifest
