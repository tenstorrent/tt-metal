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
#include "fabric_connection_l1.hpp"
#include "fabric_context.hpp"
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

// The router control block's layout, from the HAL (codegen schema: hostdev/fabric_msgs.h)
using ControlBlock = fabric_msgs::InterDomainRouterControl;

const fabric_msgs::Factory& control_layout(const InterDomainPort& port) {
    return fabric_context(port).get_hal().get_fabric_msgs_factory(tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH);
}

size_t control_offset(const InterDomainPort& port, ControlBlock::Field field) {
    return control_layout(port).offset_of<ControlBlock>(field);
}

using fabric_msgs::InterDomainCommand;

// The API's state codes are the control block's (the HAL's InterDomainState), value for value
template <fabric_msgs::InterDomainState HAL, InterDomainState API>
constexpr bool same_state = static_cast<uint32_t>(HAL) == static_cast<uint32_t>(API);
static_assert(same_state<fabric_msgs::InterDomainState::RESET, InterDomainState::RESET>);
static_assert(same_state<fabric_msgs::InterDomainState::LOCAL_HANDSHAKE, InterDomainState::LOCAL_HANDSHAKE>);
static_assert(same_state<fabric_msgs::InterDomainState::DRAIN, InterDomainState::DRAIN>);
static_assert(same_state<fabric_msgs::InterDomainState::CONNECT, InterDomainState::CONNECT>);
static_assert(same_state<fabric_msgs::InterDomainState::HANDLE_CONNECT_FAIL, InterDomainState::HANDLE_CONNECT_FAIL>);
static_assert(same_state<fabric_msgs::InterDomainState::SERVICE_TRAFFIC, InterDomainState::SERVICE_TRAFFIC>);
static_assert(same_state<fabric_msgs::InterDomainState::DISCONNECT, InterDomainState::DISCONNECT>);
static_assert(same_state<fabric_msgs::InterDomainState::WAIT_PEER_MARKER, InterDomainState::WAIT_PEER_MARKER>);
static_assert(same_state<fabric_msgs::InterDomainState::RELAY, InterDomainState::RELAY>);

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

InterDomainMetadata get_inter_domain_metadata(const InterDomainPort& port, uint32_t domain_id) {
    const auto& vc2_rx = layout_of(port).receivers[2].at(0);
    return InterDomainMetadata{
        .domain_id = domain_id,
        .vc2_receiver_channel_addr = vc2_rx.base_address,
        .vc2_receiver_channel_slots = vc2_rx.num_slots,
        .max_packet_size_bytes = static_cast<uint32_t>(router_config(port).channel_buffer_size_bytes),
        .layout_fingerprint = layout_fingerprint(port)};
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
    auto info = control_plane.get_router_connection_info(port.node, port.eth_chan, 0);
    info.edm_direction = control_plane.routing_direction_to_eth_direction(port.direction);
    const auto router = router_core(port);

    const auto& cluster = fabric_context(port).get_cluster();
    const auto worker =
        cluster.get_virtual_coordinate_from_logical_coordinates(router.chip, worker_core, CoreType::WORKER);
    const uint64_t table = metal(port).hal().get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::TENSIX_FABRIC_CONNECTIONS);
    // the worker's connection-table entry for this channel, through the HAL's layout (hostdev/fabric_msgs.h)
    const auto& layout = metal(port).hal().get_fabric_msgs_factory(tt::tt_metal::HalProgrammableCoreType::TENSIX);
    auto connections = layout.create<fabric_msgs::tensix_fabric_connections_l1_info_t>();
    const auto entry = connections.view().read_only()[port.eth_chan];
    write_connection_info(entry, info);
    write_and_flush(
        cluster,
        entry.data(),
        entry.size(),
        tt_cxy_pair(router.chip, worker),
        table + (entry.data() - connections.data()));

    const uint32_t teardown = tt::tt_metal::CreateSemaphore(program, {worker_core}, 0);
    const uint32_t buffer_index = tt::tt_metal::CreateSemaphore(program, {worker_core}, 0);
    append_worker_to_fabric_edm_sender_rt_args(port.eth_chan, teardown, buffer_index, rt_args);
}

}  // namespace tt::tt_fabric::internal
