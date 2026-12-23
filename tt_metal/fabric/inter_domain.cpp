// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/fabric/inter_domain.hpp>

#include <thread>

#include <enchantum/enchantum.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt_stl/assert.hpp>

#include "erisc_datamover_builder.hpp"
#include "fabric_builder_context.hpp"
#include "fabric_context.hpp"
#include "builder/fabric_stream_assignment.hpp"
#include <hostdevcommon/fabric_inter_domain_peer.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include "impl/context/metal_context.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_fabric::internal {

namespace {

using Clock = std::chrono::steady_clock;

tt::tt_metal::MetalContext& metal(const InterDomainPort& port) {
    return tt::tt_metal::MetalContext::instance(tt::tt_metal::ContextId{port.context});
}

const FabricContext& fabric_context(const InterDomainPort& port) {
    return metal(port).get_control_plane().get_fabric_context();
}

const FabricEriscDatamoverConfig& router_config(const InterDomainPort& port) {
    return fabric_context(port).get_builder_context().get_fabric_router_config();
}

tt_cxy_pair router_core(const InterDomainPort& port) {
    const auto& control_plane = fabric_context(port).get_control_plane();
    const ChipId chip = control_plane.get_physical_chip_id_from_fabric_node_id(port.node);
    return tt_cxy_pair(chip, fabric_context(port).get_cluster().get_virtual_eth_core_from_channel(chip, port.eth_chan));
}

uint64_t ctrl_addr(const InterDomainPort& port) {
    const auto addr = router_config(port).inter_domain_ctrl_address;
    TT_FATAL(addr != 0, "inter-domain fabric is off (TT_METAL_FABRIC_INTER_DOMAIN=1)");
    return addr;
}

// The router control block's layout, from the HAL (codegen schema: fabric_telemetry_msgs.h)
using ControlBlock = fabric_telemetry::InterDomainRouterControl;

const fabric_telemetry::Factory& control_layout(const InterDomainPort& port) {
    return fabric_context(port).get_hal().get_fabric_telemetry_factory(tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH);
}

size_t control_offset(const InterDomainPort& port, ControlBlock::Field field) {
    return control_layout(port).offset_of<ControlBlock>(field);
}

// What the host reads of a router's control block: its command (NONE once taken), its state and its oversized drops
struct Control {
    InterDomainCommand command;
    InterDomainState state;
    uint32_t oversized_drops;
};

Control read_control(const InterDomainPort& port) {
    auto block = control_layout(port).create<ControlBlock>();
    fabric_context(port).get_cluster().read_core(block.data(), block.size(), router_core(port), ctrl_addr(port));
    const auto view = block.view();
    return Control{
        .command = static_cast<InterDomainCommand>(view.command()),
        .state = static_cast<InterDomainState>(view.state()),
        .oversized_drops = view.oversized_drops()};
}

void write_and_flush(const tt::Cluster& cluster, const void* data, uint32_t size, tt_cxy_pair core, uint64_t addr) {
    cluster.write_core(data, size, core, addr);
    cluster.l1_barrier(core.chip, {tt::tt_metal::CoreCoord(core.x, core.y)});
}

void write_word(const InterDomainPort& port, size_t offset, uint32_t value) {
    write_and_flush(fabric_context(port).get_cluster(), &value, sizeof(value), router_core(port), ctrl_addr(port) + offset);
}

// The router owning a plane that splits onto aux router `port` (scenario 3): its splits on or off.
void set_split(const InterDomainPort& port, bool enabled) {
    if (!port.split_owner_chan) {
        return;
    }
    InterDomainPort owner = port;
    owner.eth_chan = *port.split_owner_chan;
    write_word(owner, control_offset(owner, ControlBlock::Field::split_enabled), enabled ? 1u : 0u);
    log_info(
        tt::LogFabric,
        "inter-domain: {} eth channel {} {} onto aux eth channel {}",
        port.node,
        owner.eth_chan,
        enabled ? "splits" : "stops splitting",
        port.eth_chan);
}

void send_command(const InterDomainPort& port, InterDomainCommand command) {
    write_word(port, control_offset(port, ControlBlock::Field::command), static_cast<uint32_t>(command));
}

template <typename Done>
std::optional<Control> wait_for(const InterDomainPort& port, Clock::time_point deadline, Done done) {
    while (true) {
        const auto c = read_control(port);
        if (done(c)) {
            return c;
        }
        if (Clock::now() > deadline) {
            return std::nullopt;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

const RouterChannelLayout& layout_of(const InterDomainPort& port) {
    const auto* layout = fabric_context(port).get_builder_context().find_router_channel_layout(port.node, port.eth_chan);
    TT_FATAL(layout != nullptr, "inter-domain: no router on {} eth channel {}", port.node, port.eth_chan);
    return *layout;
}

uint32_t layout_fingerprint(const InterDomainPort& port) {
    const auto& config = router_config(port);
    uint32_t h = 2166136261u;
    for (const size_t v :
         {config.handshake_addr,
          config.inter_domain_ctrl_address,
          control_layout(port).size_of<ControlBlock>(),
          control_offset(port, ControlBlock::Field::peer_marker),
          control_offset(port, ControlBlock::Field::marker),
          // a VC2 route spans the larger domain's grid: both ends size their headers alike
          fabric_context(port).get_fabric_packet_header_size_bytes()}) {
        h = (h ^ static_cast<uint32_t>(v)) * 16777619u;
    }
    return h;
}

}  // namespace

std::vector<InterDomainPort> get_inter_domain_ports(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto context = mesh_device.impl().get_context_id();
    auto ports = tt::tt_metal::MetalContext::instance(context)
                     .get_control_plane()
                     .get_fabric_context()
                     .get_builder_context()
                     .get_inter_domain_ports();
    for (auto& port : ports) {
        port.context = context.get();
    }
    return ports;
}

uint64_t get_inter_domain_port_asic(const InterDomainPort& port) {
    return *fabric_context(port).get_control_plane().get_asic_id_from_fabric_node_id(port.node);
}

std::vector<std::string> inter_domain_peer_problems(const InterDomainLocalEnd& local, const InterDomainMetadata& peer) {
    std::vector<std::string> out;
    if (local.peer_asic != 0 && (peer.endpoint_asic != local.peer_asic || peer.endpoint_chan != local.peer_chan)) {
        out.push_back(fmt::format(
            "it describes ASIC {:#x} channel {}, not this port's peer (ASIC {:#x} channel {})",
            peer.endpoint_asic,
            peer.endpoint_chan,
            local.peer_asic,
            local.peer_chan));
    }
    if (peer.vc2_receiver_channel_slots == 0 || peer.vc2_receiver_channel_addr == 0) {
        out.push_back("it has no VC2 receiver");
        return out;
    }
    if (!inter_domain_peer::encodable(
            peer.vc2_receiver_channel_addr, peer.vc2_receiver_channel_slots, peer.max_packet_size_bytes)) {
        out.push_back(fmt::format(
            "its VC2 receiver ({} slots of {} B from {:#x}) is past what the device's progress word holds",
            peer.vc2_receiver_channel_slots,
            peer.max_packet_size_bytes,
            peer.vc2_receiver_channel_addr));
    }
    if (peer.vc2_receiver_register != local.register_bumped) {
        out.push_back(fmt::format(
            "its VC2 receiver counts packets on register {}, but this router bumps register {}: the link would stall",
            peer.vc2_receiver_register,
            local.register_bumped));
    }
    return out;
}

InterDomainMetadata get_inter_domain_metadata(const InterDomainPort& port, uint32_t domain_id) {
    InterDomainMetadata m{
        .domain_id = domain_id,
        .max_packet_size_bytes = static_cast<uint32_t>(router_config(port).channel_buffer_size_bytes),
        .layout_fingerprint = layout_fingerprint(port),
        .endpoint_chan = port.eth_chan,
        .endpoint_asic = get_inter_domain_port_asic(port)};
    // a router whose link is down may have no VC2 receiver to offer: it relays
    if (const auto& vc2 = layout_of(port).receivers[2]; !vc2.empty()) {
        m.vc2_receiver_channel_addr = vc2.front().base_address;
        m.vc2_receiver_channel_slots = vc2.front().num_slots;
        m.vc2_receiver_register = vc2.front().credit_register;
    }
    return m;
}

InterDomainState get_inter_domain_state(const InterDomainPort& port) { return read_control(port).state; }

uint32_t get_inter_domain_oversized_drops(const InterDomainPort& port) { return read_control(port).oversized_drops; }

void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    std::chrono::milliseconds timeout) {
    TT_FATAL(
        port.has_router,
        "inter-domain: {} eth channel {} has no router ({}), can't connect over it",
        port.node,
        port.eth_chan,
        port.link_trained ? "Z isn't supported yet"
                          : "its link is down, with no live link on its side to relay through");
    TT_FATAL(
        port.link_trained,
        "inter-domain: {} eth channel {}'s link is down: its router relays through another plane's, connect that one",
        port.node,
        port.eth_chan);
    TT_FATAL(
        peer.layout_fingerprint == layout_fingerprint(port),
        "inter-domain: {} eth channel {}: domain {}'s router L1 layout differs from this one's",
        port.node,
        port.eth_chan,
        peer.domain_id);
    // the register this router's senders bump on the peer's VC2 receiver: its own VC2 receiver's
    const auto& vc2 = layout_of(port).receivers[2];
    TT_FATAL(!vc2.empty(), "inter-domain: {} eth channel {}: its router has no VC2 receiver", port.node, port.eth_chan);
    const uint32_t register_bumped = vc2.front().credit_register;
    const auto problems = inter_domain_peer_problems(
        {.register_bumped = register_bumped, .peer_asic = port.peer_asic, .peer_chan = port.peer_chan}, peer);
    TT_FATAL(
        problems.empty(),
        "inter-domain: {} eth channel {}: refusing domain {}'s record: {}",
        port.node,
        port.eth_chan,
        peer.domain_id,
        fmt::format("{}", fmt::join(problems, "; ")));
    const auto before = read_control(port);
    TT_FATAL(
        before.state == InterDomainState::DRAIN && before.command == InterDomainCommand::NONE,
        "inter-domain: {} eth channel {} is {}, not DRAIN",
        port.node,
        port.eth_chan,
        enchantum::to_string(before.state));
    // the peer's slots may be smaller than this router's (its packets too large for one go as pieces) or larger
    const auto header_size = static_cast<uint32_t>(fabric_context(port).get_fabric_packet_header_size_bytes());
    const auto slot_size = static_cast<uint32_t>(router_config(port).channel_buffer_size_bytes);
    TT_FATAL(
        peer.max_packet_size_bytes > header_size && peer.max_packet_size_bytes % 16 == 0,
        "inter-domain: {} eth channel {}: domain {}'s packet size {} B isn't a multiple of 16 B over the {} B header",
        port.node,
        port.eth_chan,
        peer.domain_id,
        peer.max_packet_size_bytes,
        header_size);
    if (peer.max_packet_size_bytes < slot_size) {
        const uint32_t peer_payload = peer.max_packet_size_bytes - header_size;
        const uint32_t most_pieces = (slot_size - header_size + peer_payload - 1) / peer_payload;
        TT_FATAL(
            peer.vc2_receiver_channel_slots >= most_pieces,
            "inter-domain: {} eth channel {}: domain {}'s {} receiver slots of {} B can't take one {} B packet",
            port.node,
            port.eth_chan,
            peer.domain_id,
            peer.vc2_receiver_channel_slots,
            peer.max_packet_size_bytes,
            slot_size);
        // a router's piece ledger holds a packet's pieces - 1 in a byte, 0xFF marking a dropped packet
        TT_FATAL(
            most_pieces <= 255,
            "inter-domain: {} eth channel {}: one {} B packet would go as {} of domain {}'s {} B packets, over 255",
            port.node,
            port.eth_chan,
            slot_size,
            most_pieces,
            peer.domain_id,
            peer.max_packet_size_bytes);
        log_info(
            tt::LogFabric,
            "inter-domain: {} eth channel {}: domain {}'s packets are {} B, this domain's {} B: unicast writes over "
            "{} B of payload go as up to {} packets",
            port.node,
            port.eth_chan,
            peer.domain_id,
            peer.max_packet_size_bytes,
            slot_size,
            peer_payload,
            most_pieces);
    }

    write_word(port, control_offset(port, ControlBlock::Field::oversized_drops), 0);
    write_word(port, control_offset(port, ControlBlock::Field::local_domain_id), domain_id);
    write_word(port, control_offset(port, ControlBlock::Field::peer_domain_id), peer.domain_id);
    write_word(port, control_offset(port, ControlBlock::Field::peer_vc2_receiver_addr), peer.vc2_receiver_channel_addr);
    write_word(port, control_offset(port, ControlBlock::Field::peer_vc2_receiver_slots), peer.vc2_receiver_channel_slots);
    write_word(port, control_offset(port, ControlBlock::Field::peer_max_packet_size_bytes), peer.max_packet_size_bytes);
    send_command(port, InterDomainCommand::CONNECT);

    auto settled = [](const Control& c) { return c.command == InterDomainCommand::NONE; };
    auto c = wait_for(port, Clock::now() + timeout, settled);
    if (!c) {
        send_command(port, InterDomainCommand::ABORT);
        (void)wait_for(port, Clock::now() + std::chrono::seconds(5), settled);
        TT_THROW("inter-domain: {} eth channel {}: no peer within {} ms", port.node, port.eth_chan, timeout.count());
    }
    TT_FATAL(
        c->state == InterDomainState::SERVICE_TRAFFIC,
        "inter-domain: {} eth channel {}: connect to domain {} failed (peer metadata doesn't match this router)",
        port.node,
        port.eth_chan,
        peer.domain_id);
    log_info(
        tt::LogFabric,
        "inter-domain: {} eth channel {} connected, domain {} -> {}",
        port.node,
        port.eth_chan,
        domain_id,
        peer.domain_id);
    // splits onto an aux router run while it is connected: the peer's end forwards them on its plane, or (an aux router
    // there too) relays them into its own owner's receive relay (scenario 4)
    set_split(port, true);
}

void disconnect_inter_domain(const InterDomainPort& port, bool force, std::chrono::milliseconds timeout) {
    TT_FATAL(
        port.has_router && port.link_trained,
        "inter-domain: {} eth channel {} has no connectable router (its link is down or it has none)",
        port.node,
        port.eth_chan);
    auto drained = [](const Control& c) {
        return c.command == InterDomainCommand::NONE && c.state == InterDomainState::DRAIN;
    };
    // nothing more splits onto it: what already did drains with the rest of its traffic
    set_split(port, false);
    send_command(port, force ? InterDomainCommand::FORCE_DISCONNECT : InterDomainCommand::DISCONNECT);
    if (!wait_for(port, Clock::now() + timeout, drained)) {
        log_warning(
            tt::LogFabric,
            "inter-domain: {} eth channel {}: no disconnect from the peer, forcing",
            port.node,
            port.eth_chan);
        send_command(port, InterDomainCommand::FORCE_DISCONNECT);
        TT_FATAL(
            wait_for(port, Clock::now() + std::chrono::seconds(5), drained),
            "inter-domain: {} eth channel {}: router did not go back to DRAIN",
            port.node,
            port.eth_chan);
    }
    const uint32_t drops = get_inter_domain_oversized_drops(port);
    if (drops != 0) {
        log_warning(
            tt::LogFabric,
            "inter-domain: {} eth channel {}: dropped {} packets too large for the peer's slots (only unicast writes, "
            "fused with an atomic increment or not, are split)",
            port.node,
            port.eth_chan,
            drops);
    }
}

void append_inter_domain_connection_rt_args(
    const InterDomainPort& port,
    tt::tt_metal::Program& program,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& rt_args) {
    const auto& control_plane = fabric_context(port).get_control_plane();
    const auto router = router_core(port);
    auto info = control_plane.get_worker_connection_info(port.node, port.eth_chan);
    info.edm_direction = control_plane.routing_direction_to_eth_direction(port.direction);

    const auto& cluster = fabric_context(port).get_cluster();
    const auto worker =
        cluster.get_virtual_coordinate_from_logical_coordinates(router.chip, worker_core, CoreType::WORKER);
    const uint64_t table = metal(port).hal().get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::TENSIX_FABRIC_CONNECTIONS);
    write_and_flush(
        cluster,
        &info,
        sizeof(info),
        tt_cxy_pair(router.chip, worker),
        table + offsetof(tensix_fabric_connections_l1_info_t, read_only) + port.eth_chan * sizeof(info));

    const uint32_t teardown = tt::tt_metal::CreateSemaphore(program, {worker_core}, 0);
    const uint32_t buffer_index = tt::tt_metal::CreateSemaphore(program, {worker_core}, 0);
    append_worker_to_fabric_edm_sender_rt_args(port.eth_chan, teardown, buffer_index, rt_args);
}

}  // namespace tt::tt_fabric::internal
