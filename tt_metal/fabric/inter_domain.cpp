// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/fabric/inter_domain.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>

#include <enchantum/enchantum.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt_stl/assert.hpp>

#include "erisc_datamover_builder.hpp"
#include "fabric_builder_context.hpp"
#include "fabric_context.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "distributed/mesh_device_view_impl.hpp"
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
    return fabric_context(port).get_hal().get_fabric_telemetry_factory(
        tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH);
}

size_t control_offset(const InterDomainPort& port, ControlBlock::Field field) {
    return control_layout(port).offset_of<ControlBlock>(field);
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

// Request numbering relies on a single host writer per port.
uint32_t send_command(const InterDomainPort& port, InterDomainCommand command, uint32_t previous_request) {
    const uint32_t request = next_inter_domain_request(previous_request, command);
    write_word(port, control_offset(port, ControlBlock::Field::command), request);
    return request;
}

bool request_pending(const InterDomainRouterControl& c) {
    return inter_domain_request_pending(c.command, c.command_ack);
}

template <typename Done>
std::optional<InterDomainRouterControl> wait_for(const InterDomainPort& port, Clock::time_point deadline, Done done) {
    while (true) {
        const auto control = get_inter_domain_control(port);
        if (done(control)) {
            return control;
        }
        if (Clock::now() > deadline) {
            return std::nullopt;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// Whether `request` finished by `deadline` with the router in one of the states `settled` (any state if empty).
// A control block read can span a state transition. Callers that need the outcome must sample the state
// again after observing the acknowledgment.
bool wait_finished(
    const InterDomainPort& port,
    uint32_t request,
    Clock::time_point deadline,
    std::initializer_list<InterDomainState> settled) {
    return wait_for(
               port,
               deadline,
               [request, settled](const InterDomainRouterControl& c) {
                   return c.command_ack == request &&
                          (settled.size() == 0 || std::find(settled.begin(), settled.end(), c.state) != settled.end());
               })
        .has_value();
}

constexpr auto kRouterAnswer = std::chrono::seconds(5);

// The peer increments this stream directly, so its ID must agree across both router layouts.
uint32_t vc2_packets_received_stream_id(const InterDomainPort& port) {
    // VC2 follows VC0 directly on routers without VC1, as in VC2_RECEIVER_CHANNEL.
    const auto& builder = fabric_context(port).get_builder_context();
    const uint32_t channel = builder.get_router_channel_layout(port.node, port.eth_chan).senders[1].empty() ? 1 : 2;
    const auto& streams = builder.get_stream_assignment(port.node.mesh_id);
    TT_FATAL(
        streams.has(StreamRole::RECEIVER_PKTS_SENT, channel, 0),
        "inter-domain: {} eth channel {}: no packets-received stream for VC2's receiver channel {}",
        port.node,
        port.eth_chan,
        channel);
    return streams.id(StreamRole::RECEIVER_PKTS_SENT, channel, 0);
}

uint32_t layout_fingerprint(const InterDomainPort& port) {
    const auto& config = router_config(port);
    uint32_t h = 2166136261u;
    for (const size_t v :
         {config.inter_domain_ctrl_address,
          config.inter_domain_ctrl_size,
          control_offset(port, ControlBlock::Field::command_ack),
          control_offset(port, ControlBlock::Field::peer_marker),
          control_offset(port, ControlBlock::Field::peer_connection_id),
          control_offset(port, ControlBlock::Field::peer_mesh_id),
          control_offset(port, ControlBlock::Field::peer_device_id),
          control_offset(port, ControlBlock::Field::marker),
          control_offset(port, ControlBlock::Field::refused_packets),
          control_offset(port, ControlBlock::Field::oversized_drops),
          control_offset(port, ControlBlock::Field::peer_flag_reserved),
          control_offset(port, ControlBlock::Field::peer_flag),
          control_offset(port, ControlBlock::Field::invalid_source_fault),
          control_offset(port, ControlBlock::Field::wave_generation),
          control_offset(port, ControlBlock::Field::connection_id),
          // the peer's credit frames copy its receiver's counter block over this sender's
          config.to_sender_channel_remote_ack_counters_base_addr,
          config.to_sender_channel_remote_completion_counters_base_addr,
          config.receiver_channel_remote_ack_counters_base_addr,
          config.receiver_channel_remote_completion_counters_base_addr,
          size_t{vc2_packets_received_stream_id(port)},
          // the receiver indexes its per-sender-channel credit arrays (NUM_SENDER_CHANNELS) by the peer's channel id
          config.num_used_sender_channels,
          // a VC2 route spans the larger domain's grid: both ends size their headers alike
          fabric_context(port).get_fabric_packet_header_size_bytes()}) {
        h = (h ^ static_cast<uint32_t>(v)) * 16777619u;
    }
    return h;
}

bool wave_pending(const InterDomainPort& port, const InterDomainRouterControl& c) {
    TT_FATAL(
        c.marker_target == 0 || c.marker_count <= c.marker_target,
        "inter-domain: {} eth channel {}: {} drain markers counted, more than its target {}",
        port.node,
        port.eth_chan,
        c.marker_count,
        c.marker_target);
    return c.marker_target != 0 && c.marker_count < c.marker_target;
}

// Reject a nonzero target from any configuration other than this domain. Reads no device memory.
void check_wave_target(const InterDomainPort& port, const InterDomainRouterControl& control, uint32_t target) {
    TT_FATAL(
        control.marker_target == 0 || control.marker_target == target,
        "inter-domain: {} eth channel {}: drain towards domain {} has target {} but requires {} domain chips",
        port.node,
        port.eth_chan,
        control.peer_domain_id,
        control.marker_target,
        target);
}

// A complete wave whose drop counters the host has not recorded: its markers came after the cleanup stopped waiting.
bool wave_unrecorded(const InterDomainPort& port, const InterDomainRouterControl& c) {
    return c.marker_target != 0 && !wave_pending(port, c) && c.wave_drops_recorded == 0;
}

bool drops_moved_since_confirmed(const InterDomainPort& port, const InterDomainRouterControl& c) {
    return c.marker_target != 0 && !wave_pending(port, c) &&
           (c.sender_drained_packets != c.confirmed_sender_drained_packets ||
            c.drained_packets != c.confirmed_drained_packets);
}

// The wave line goes first: a stale recorded word left by an interrupted call costs the new wave a restart, while a
// cleared word over the old complete wave would let a retry confirm it.
void write_wave(const InterDomainPort& port, uint32_t count, uint32_t target, uint32_t generation) {
    write_word(port, control_offset(port, ControlBlock::Field::marker_count), count);
    write_word(port, control_offset(port, ControlBlock::Field::marker_target), target);
    write_word(port, control_offset(port, ControlBlock::Field::confirmed_sender_drained_packets), 0);
    write_word(port, control_offset(port, ControlBlock::Field::confirmed_drained_packets), 0);
    write_word(port, control_offset(port, ControlBlock::Field::wave_drops_recorded), 0);
    write_word(port, control_offset(port, ControlBlock::Field::wave_generation), generation);
}

bool drained(const InterDomainRouterControl& c) { return !request_pending(c) && c.state == InterDomainState::DRAIN; }

// Logs the packets too large for the peer's slots that the router dropped since its last connect, if any.
void warn_oversized_drops(const InterDomainPort& port, uint32_t drops) {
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

}  // namespace

std::vector<InterDomainPort> get_inter_domain_ports(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto context = mesh_device.impl().get_context_id();
    const auto& fabric = mesh_device.impl().metal_env().get_control_plane().get_fabric_context();
    auto ports = fabric.get_builder_context().get_inter_domain_ports();
    for (auto& port : ports) {
        port.context = context.get();
    }
    return ports;
}

uint64_t get_inter_domain_port_asic(const InterDomainPort& port) {
    return *fabric_context(port).get_control_plane().get_asic_id_from_fabric_node_id(port.node);
}

InterDomainMetadata get_inter_domain_metadata(const InterDomainPort& port, uint32_t domain_id) {
    const auto& builder = fabric_context(port).get_builder_context();
    const auto& vc2_rx = builder.get_router_channel_layout(port.node, port.eth_chan).receivers[2].at(0);
    return InterDomainMetadata{
        .domain_id = domain_id,
        .vc2_receiver_channel_addr = vc2_rx.base_address,
        .vc2_receiver_channel_slots = vc2_rx.num_slots,
        .max_packet_size_bytes = static_cast<uint32_t>(router_config(port).channel_buffer_size_bytes),
        .layout_fingerprint = layout_fingerprint(port)};
}

InterDomainRouterControl get_inter_domain_control(const InterDomainPort& port) {
    const auto addr = ctrl_addr(port);
    const size_t size = router_config(port).inter_domain_ctrl_size;
    TT_FATAL(
        size == sizeof(InterDomainRouterControl),
        "inter-domain: the HAL's control block is {} bytes, the router's {}",
        size,
        sizeof(InterDomainRouterControl));
    InterDomainRouterControl control{};
    fabric_context(port).get_cluster().read_core(&control, sizeof(control), router_core(port), addr);
    return control;
}

uint32_t get_inter_domain_oversized_drops(const InterDomainPort& port) {
    return get_inter_domain_control(port).oversized_drops;
}

void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    uint32_t connection_id,
    std::chrono::milliseconds timeout) {
    TT_FATAL(
        connection_id != 0, "inter-domain: {} eth channel {}: connection ID must be nonzero", port.node, port.eth_chan);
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
        timeout.count() > 0 && timeout.count() <= std::numeric_limits<uint32_t>::max(),
        "inter-domain: {} eth channel {}: connect timeout {} ms is not in 1..{} ms",
        port.node,
        port.eth_chan,
        timeout.count(),
        std::numeric_limits<uint32_t>::max());
    TT_FATAL(
        peer.layout_fingerprint == layout_fingerprint(port),
        "inter-domain: {} eth channel {}: domain {}'s router L1 layout differs from this one's",
        port.node,
        port.eth_chan,
        peer.domain_id);
    const auto before = get_inter_domain_control(port);
    check_wave_target(port, before, fabric_context(port).get_inter_domain_mesh().domain_chip.size());
    TT_FATAL(
        before.state == InterDomainState::DRAIN,
        "inter-domain: {} eth channel {} is {}, not DRAIN",
        port.node,
        port.eth_chan,
        enchantum::to_string(before.state));
    TT_FATAL(
        !request_pending(before),
        "inter-domain: {} eth channel {} has an unfinished request {:#x} (finished {:#x})",
        port.node,
        port.eth_chan,
        before.command,
        before.command_ack);
    TT_FATAL(
        !wave_pending(port, before),
        "inter-domain: {} eth channel {}: its drain towards domain {} is not confirmed ({} of {} markers)",
        port.node,
        port.eth_chan,
        before.peer_domain_id,
        before.marker_count,
        before.marker_target);
    TT_FATAL(
        !wave_unrecorded(port, before),
        "inter-domain: {} eth channel {}: its drain towards domain {} is not confirmed ({} of {} markers, drop "
        "counters not recorded: run the cleanup again)",
        port.node,
        port.eth_chan,
        before.peer_domain_id,
        before.marker_count,
        before.marker_target);
    TT_FATAL(
        !drops_moved_since_confirmed(port, before),
        "inter-domain: {} eth channel {} dropped packets after its drain was confirmed: sender {} (confirmed {}), "
        "receiver {} (confirmed {})",
        port.node,
        port.eth_chan,
        before.sender_drained_packets,
        before.confirmed_sender_drained_packets,
        before.drained_packets,
        before.confirmed_drained_packets);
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

    write_word(port, control_offset(port, ControlBlock::Field::local_domain_id), domain_id);
    write_word(port, control_offset(port, ControlBlock::Field::peer_domain_id), peer.domain_id);
    write_word(port, control_offset(port, ControlBlock::Field::peer_vc2_receiver_addr), peer.vc2_receiver_channel_addr);
    write_word(port, control_offset(port, ControlBlock::Field::peer_vc2_receiver_slots), peer.vc2_receiver_channel_slots);
    write_word(port, control_offset(port, ControlBlock::Field::peer_max_packet_size_bytes), peer.max_packet_size_bytes);
    write_word(port, control_offset(port, ControlBlock::Field::connection_id), connection_id);
    const uint32_t request = send_command(port, InterDomainCommand::CONNECT, before.command);

    const bool aborted = !wait_finished(port, request, Clock::now() + timeout, {});
    if (aborted) {
        const uint32_t abort = send_command(port, InterDomainCommand::ABORT, request);
        if (!wait_finished(port, abort, Clock::now() + kRouterAnswer, {})) {
            const auto after = get_inter_domain_control(port);
            TT_THROW(
                "inter-domain: {} eth channel {}: router did not answer: connect {:#x} and abort {:#x} unfinished "
                "(finished {:#x}), state {}",
                port.node,
                port.eth_chan,
                request,
                abort,
                after.command_ack,
                enchantum::to_string(after.state));
        }
    }
    const auto after = get_inter_domain_control(port);
    if (after.state != InterDomainState::SERVICE_TRAFFIC) {
        TT_FATAL(
            after.state == InterDomainState::DRAIN,
            "inter-domain: {} eth channel {}: connect to domain {} left the router in {}",
            port.node,
            port.eth_chan,
            peer.domain_id,
            enchantum::to_string(after.state));
        write_word(port, control_offset(port, ControlBlock::Field::peer_domain_id), before.peer_domain_id);
        TT_THROW(
            "inter-domain: {} eth channel {}: {}",
            port.node,
            port.eth_chan,
            aborted
                ? fmt::format("no peer within {} ms", timeout.count())
                : fmt::format("connect to domain {} failed (peer metadata doesn't match this router)", peer.domain_id));
    }
    if (before.marker_target != 0) {
        write_wave(port, 0, 0, before.wave_generation);
    }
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

void disconnect_inter_domain(const InterDomainPort& port, std::chrono::milliseconds timeout) {
    TT_FATAL(
        port.has_router && port.link_trained,
        "inter-domain: {} eth channel {} has no connectable router (its link is down or it has none)",
        port.node,
        port.eth_chan);
    TT_FATAL(
        timeout.count() > 0 && timeout.count() <= std::numeric_limits<uint32_t>::max(),
        "inter-domain: {} eth channel {}: disconnect timeout {} ms is not in 1..{} ms",
        port.node,
        port.eth_chan,
        timeout.count(),
        std::numeric_limits<uint32_t>::max());
    // nothing more splits onto it: what already did drains with the rest of its traffic
    set_split(port, false);
    const auto before = get_inter_domain_control(port);
    if (drained(before)) {
        warn_oversized_drops(port, before.oversized_drops);
        return;
    }
    write_word(
        port, control_offset(port, ControlBlock::Field::disconnect_timeout_ms), static_cast<uint32_t>(timeout.count()));
    const uint32_t request = send_command(port, InterDomainCommand::DISCONNECT, before.command);
    if (!wait_finished(
            port,
            request,
            Clock::now() + timeout + kRouterAnswer,
            {InterDomainState::DRAIN, InterDomainState::NOTIFY_HOST})) {
        const auto after = get_inter_domain_control(port);
        TT_THROW(
            "inter-domain: {} eth channel {}: router did not answer: disconnect {:#x} unfinished (finished {:#x}) {} "
            "s after its {} ms timeout, state {}",
            port.node,
            port.eth_chan,
            request,
            after.command_ack,
            kRouterAnswer.count(),
            timeout.count(),
            enchantum::to_string(after.state));
    }
    const auto after = get_inter_domain_control(port);
    if (after.state != InterDomainState::DRAIN) {
        TT_FATAL(
            after.state == InterDomainState::NOTIFY_HOST,
            "inter-domain: {} eth channel {}: disconnect left the router in {}",
            port.node,
            port.eth_chan,
            enchantum::to_string(after.state));
        TT_FATAL(
            after.invalid_source_fault == 0,
            "inter-domain: {} eth channel {}: invalid source channel {} from domain {}, router in NOTIFY_HOST "
            "until force_disconnect_inter_domain_peer resets it",
            port.node,
            port.eth_chan,
            after.invalid_source_fault,
            after.peer_domain_id);
        TT_THROW(
            "inter-domain: {} eth channel {}: no disconnect marker from the peer: the router timed out waiting and is "
            "in NOTIFY_HOST until force_disconnect_inter_domain_peer resets it",
            port.node,
            port.eth_chan);
    }
    warn_oversized_drops(port, after.oversized_drops);
}

namespace {

using tt::tt_metal::distributed::multihost::DistributedContext;
using tt::tt_metal::distributed::multihost::ReduceOp;

// Return only chips this process owns in the supplied root. Throws before any port is read for a submesh.
std::vector<FabricNodeId> local_drain_chips(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t peer_domain_id) {
    TT_FATAL(
        mesh_device.is_parent_mesh(),
        "inter-domain: drain towards domain {} needs a root mesh device, not a submesh of {} chips; nothing was "
        "changed",
        peer_domain_id,
        mesh_device.num_devices());
    std::vector<FabricNodeId> nodes;
    const auto& view = mesh_device.get_view().impl();
    for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh_device.shape())) {
        if (view.is_local(coord)) {
            nodes.push_back(mesh_device.get_fabric_node_id(coord));
        }
    }
    return nodes;
}

// Check the timeout in milliseconds before any router is modified.
void check_drain_timeout(uint32_t peer_domain_id, std::chrono::milliseconds timeout) {
    TT_FATAL(
        timeout.count() > 0 && timeout.count() <= std::numeric_limits<uint32_t>::max(),
        "inter-domain: drain towards domain {}: timeout {} ms is not in 1..{} ms; nothing was changed",
        peer_domain_id,
        timeout.count(),
        std::numeric_limits<uint32_t>::max());
}

struct LocalDrain {
    InterDomainPort port;
    InterDomainRouterControl before;
    uint32_t generation;
    bool initialize;
};

// Read and validate every matching locally owned port before writing any. An existing coordinated wave requires
// its original owner state, which a fresh call cannot reconstruct from the router's aggregate marker count.
std::vector<LocalDrain> prepare_local_drains(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    ttsl::Span<const FabricNodeId> local_chips,
    uint32_t peer_domain_id,
    uint32_t target,
    bool resume_existing) {
    std::vector<LocalDrain> drains;
    std::set<std::pair<FabricNodeId, chan_id_t>> ports;
    for (const auto& port : get_inter_domain_ports(mesh_device)) {
        if (!port.has_router || !port.link_trained || std::ranges::find(local_chips, port.node) == local_chips.end()) {
            continue;
        }
        TT_FATAL(
            ports.emplace(port.node, port.eth_chan).second,
            "inter-domain: duplicate port {} eth channel {}",
            port.node,
            port.eth_chan);
        const auto control = get_inter_domain_control(port);
        if (control.peer_domain_id != peer_domain_id) {
            continue;
        }
        check_wave_target(port, control, target);
        const bool pending = wave_pending(port, control);
        const bool unrecorded = wave_unrecorded(port, control);
        if (drained(control) && !pending && !unrecorded && !drops_moved_since_confirmed(port, control)) {
            continue;
        }
        TT_FATAL(
            resume_existing || (!pending && !unrecorded),
            "inter-domain: {} eth channel {} already has an unfinished drain wave towards domain {}. Resume it "
            "with its original InterDomainPeerDrain",
            port.node,
            port.eth_chan,
            peer_domain_id);
        const bool initialize = !pending && !unrecorded;
        TT_FATAL(
            !initialize || control.wave_generation < std::numeric_limits<uint32_t>::max(),
            "inter-domain: {} eth channel {} exhausted drain generations at {}",
            port.node,
            port.eth_chan,
            control.wave_generation);
        drains.push_back({port, control, control.wave_generation + static_cast<uint32_t>(initialize), initialize});
    }
    return drains;
}

// Owner only. Start new waves with the exit chip's contribution and force affected ports to DRAIN. Existing waves
// keep their generation and count. Marker producers must wait for the owner before sending.
void force_local_drains(
    ttsl::Span<const LocalDrain> drains, uint32_t peer_domain_id, uint32_t target, std::chrono::milliseconds timeout) {
    for (const auto& [port, control, generation, initialize] : drains) {
        set_split(port, false);
        if (initialize) {
            if (drops_moved_since_confirmed(port, control)) {
                log_info(
                    tt::LogFabric,
                    "inter-domain: {} eth channel {}: drain towards domain {}: its wave is complete ({} of {} markers) "
                    "but drops moved since it was confirmed (sender {}, confirmed {}; receiver {}, confirmed {}): a "
                    "new wave starts",
                    port.node,
                    port.eth_chan,
                    peer_domain_id,
                    control.marker_count,
                    control.marker_target,
                    control.sender_drained_packets,
                    control.confirmed_sender_drained_packets,
                    control.drained_packets,
                    control.confirmed_drained_packets);
            }
            write_wave(port, 1, target, generation);
        }
        if (!drained(control)) {
            const uint32_t request = send_command(port, InterDomainCommand::FORCE_DISCONNECT, control.command);
            TT_FATAL(
                wait_finished(port, request, Clock::now() + timeout, {InterDomainState::DRAIN}),
                "inter-domain: {} eth channel {}: forced router did not go back to DRAIN within {} ms",
                port.node,
                port.eth_chan,
                timeout.count());
            warn_oversized_drops(port, get_inter_domain_oversized_drops(port));
        }
    }
}

// Validate an active control block against a descriptor on its owning host. Throws before recording any drops.
void check_wave_identity(
    const InterDomainPort& port,
    const InterDomainRouterControl& control,
    const InterDomainDrainWave& wave,
    uint32_t target) {
    check_wave_target(port, control, target);
    TT_FATAL(
        drained(control) && control.marker_target == target && control.peer_domain_id == wave.peer_domain_id &&
            control.wave_generation == wave.generation,
        "inter-domain: {} eth channel {} stale drain wave towards domain {} (generation {}, current {})",
        port.node,
        port.eth_chan,
        wave.peer_domain_id,
        wave.generation,
        control.wave_generation);
}

// Snapshot the drop counts after seeing the matching marker count complete. Returns nullopt on deadline.
std::optional<InterDomainRouterControl> wait_for_wave(
    const InterDomainPort& port, const InterDomainDrainWave& wave, uint32_t target, Clock::time_point deadline) {
    const auto complete = wait_for(port, deadline, [&](const InterDomainRouterControl& control) {
        check_wave_identity(port, control, wave, target);
        return !wave_pending(port, control);
    });
    if (!complete) {
        return std::nullopt;
    }
    // The read that saw the wave complete read the drop counters before marker_count, so they are read again.
    const auto control = get_inter_domain_control(port);
    check_wave_identity(port, control, wave, target);
    TT_FATAL(
        !wave_pending(port, control), "inter-domain: {} eth channel {} lost drain markers", port.node, port.eth_chan);
    return control;
}

// Record the fresh snapshot before setting the recorded flag, so interruption leaves the wave resumable.
void record_wave(const InterDomainPort& port, const InterDomainRouterControl& control) {
    write_word(
        port,
        control_offset(port, ControlBlock::Field::confirmed_sender_drained_packets),
        control.sender_drained_packets);
    write_word(port, control_offset(port, ControlBlock::Field::confirmed_drained_packets), control.drained_packets);
    write_word(port, control_offset(port, ControlBlock::Field::wave_drops_recorded), 1);
}

// Format the latest marker count for a drain whose wait expired. Reads the owner's control block.
std::string missing_wave(const InterDomainPort& port) {
    const auto control = get_inter_domain_control(port);
    return fmt::format(
        " {} eth channel {} ({} of {} markers);",
        port.node,
        port.eth_chan,
        control.marker_count,
        control.marker_target);
}

// Describe one initialized local exit so other hosts can route to it using the same preset as their old traffic.
InterDomainDrainWave describe_wave(const LocalDrain& drain, uint32_t peer_domain_id) {
    return {
        .marker = get_inter_domain_drain_marker(drain.port),
        .eth_chan = drain.port.eth_chan,
        .plane = drain.port.plane,
        .direction = drain.port.direction,
        .generation = drain.generation,
        .peer_domain_id = peer_domain_id};
}

}  // namespace

std::vector<InterDomainPort> force_disconnect_inter_domain_peer(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::chrono::milliseconds timeout) {
    check_drain_timeout(peer_domain_id, timeout);
    const auto local_chips = local_drain_chips(mesh_device, peer_domain_id);
    const auto& domain =
        mesh_device.impl().metal_env().get_control_plane().get_fabric_context().get_inter_domain_mesh();
    domain.validate_drain_membership(local_chips, peer_domain_id);
    const auto target = static_cast<uint32_t>(domain.domain_chip.size());
    const auto drains = prepare_local_drains(mesh_device, local_chips, peer_domain_id, target, true);
    force_local_drains(drains, peer_domain_id, target, timeout);

    const auto deadline = Clock::now() + timeout;
    std::string missing;
    std::vector<InterDomainPort> ports;
    for (const auto& drain : drains) {
        const auto complete = wait_for_wave(drain.port, describe_wave(drain, peer_domain_id), target, deadline);
        if (complete) {
            record_wave(drain.port, *complete);
            ports.push_back(drain.port);
        } else {
            missing += missing_wave(drain.port);
        }
    }
    if (!missing.empty()) {
        TT_THROW(
            "inter-domain: drain towards domain {} not confirmed within {} ms, routers left in DRAIN:{}",
            peer_domain_id,
            timeout.count(),
            missing);
    }
    return ports;
}

InterDomainDrainMarker get_inter_domain_drain_marker(const InterDomainPort& port) {
    TT_FATAL(port.has_router, "inter-domain: {} eth channel {} has no router", port.node, port.eth_chan);
    const auto core = router_core(port);
    const uint64_t ctrl = ctrl_addr(port);
    return InterDomainDrainMarker{
        .exit_node = port.node,
        .router_core = tt::tt_metal::CoreCoord(core.x, core.y),
        .payload_addr = static_cast<uint32_t>(ctrl + control_offset(port, ControlBlock::Field::marker_payload)),
        .count_addr = static_cast<uint32_t>(ctrl + control_offset(port, ControlBlock::Field::marker_count))};
}

namespace {

enum class DrainPhase : uint32_t { Begin, Resume, ReuseDescriptors, Confirm };

// Match the peer and host operation on every healthy rank before branching into further collectives.
void agree_drain_phase(
    const DistributedContext& domain, uint32_t peer, DrainPhase phase, ttsl::Span<const InterDomainDrainWave> waves) {
    std::array<uint32_t, 6> local{peer, static_cast<uint32_t>(phase)};
    if (!waves.empty()) {
        const auto& first = waves.front();
        local[2] = *first.marker.exit_node.mesh_id;
        local[3] = first.marker.exit_node.chip_id;
        local[4] = first.eth_chan;
        local[5] = first.generation;
    }
    std::vector<decltype(local)> all(*domain.size());
    domain.all_gather(ttsl::as_writable_bytes(ttsl::make_span(local)), ttsl::as_writable_bytes(ttsl::Span(all)));
    TT_FATAL(
        std::ranges::all_of(all, [&](const auto& other) { return other == local; }),
        "inter-domain: healthy ranks disagree on the drain peer, operation or wave (peer {}, phase {})",
        peer,
        static_cast<uint32_t>(phase));
}

// Every healthy-domain rank completes the same vote even when only one hits a local error.
template <typename Work>
void drain_collective(const DistributedContext& domain, std::string_view operation, Work work) {
    std::exception_ptr error;
    try {
        work();
    } catch (...) {
        error = std::current_exception();
    }
    uint32_t local_ok = !error;
    uint32_t all_ok = 0;
    domain.all_reduce<uint32_t>({&local_ok, 1}, {&all_ok, 1}, ReduceOp::LAND);
    if (error) {
        std::rethrow_exception(error);
    }
    TT_FATAL(all_ok, "inter-domain: another rank failed drain {}", operation);
}

// Collective on the healthy domain. Gather counts and padded records, then flatten each rank's actual contribution.
template <typename Record>
std::vector<Record> gather_drain_records(const DistributedContext& domain, ttsl::Span<const Record> mine) {
    static_assert(std::has_unique_object_representations_v<Record>);
    const int rank_count = *domain.size();
    constexpr int max_ranks = std::numeric_limits<int>::max() / sizeof(uint64_t);
    TT_FATAL(
        rank_count > 0 && rank_count <= max_ranks,
        "inter-domain: invalid rank count {} for a drain exchange",
        rank_count);
    const auto ranks = static_cast<size_t>(rank_count);
    uint64_t count = mine.size();
    std::vector<uint64_t> counts(ranks);
    domain.all_gather(ttsl::as_writable_bytes(ttsl::Span(&count, 1)), ttsl::as_writable_bytes(ttsl::Span(counts)));
    const size_t stride = *std::ranges::max_element(counts);
    if (stride == 0) {
        return {};
    }
    TT_FATAL(
        stride <= std::numeric_limits<int>::max() / sizeof(Record) / ranks,
        "inter-domain: {}-rank drain exchange of {} records per rank exceeds MPI byte counts",
        ranks,
        stride);
    std::vector<Record> send(stride);
    std::ranges::copy(mine, send.begin());
    std::vector<Record> gathered(ranks * stride);
    domain.all_gather(ttsl::as_writable_bytes(ttsl::Span(send)), ttsl::as_writable_bytes(ttsl::Span(gathered)));
    std::vector<Record> records;
    for (size_t rank = 0; rank < counts.size(); ++rank) {
        const auto first = gathered.begin() + rank * stride;
        records.insert(records.end(), first, first + counts[rank]);
    }
    return records;
}

struct DrainParticipant {
    uint32_t mesh;
    uint32_t chip;
};

struct DrainWaveRecord {
    uint32_t mesh;
    uint32_t chip;
    uint32_t eth_chan;
    uint32_t plane;
    uint32_t direction;
    uint32_t core_x;
    uint32_t core_y;
    uint32_t payload_addr;
    uint32_t count_addr;
    uint32_t generation;
    uint32_t peer;
};

// Encode a local descriptor to exchange with other hosts in the healthy domain.
DrainWaveRecord encode_wave(const InterDomainDrainWave& wave) {
    return {
        *wave.marker.exit_node.mesh_id,
        wave.marker.exit_node.chip_id,
        wave.eth_chan,
        wave.plane,
        static_cast<uint32_t>(wave.direction),
        static_cast<uint32_t>(wave.marker.router_core.x),
        static_cast<uint32_t>(wave.marker.router_core.y),
        wave.marker.payload_addr,
        wave.marker.count_addr,
        wave.generation,
        wave.peer_domain_id};
}

// Decode a descriptor produced by encode_wave on a participating rank.
InterDomainDrainWave decode_wave(const DrainWaveRecord& wave) {
    return {
        .marker =
            {.exit_node = FabricNodeId{MeshId{wave.mesh}, wave.chip},
             .router_core = tt::tt_metal::CoreCoord(wave.core_x, wave.core_y),
             .payload_addr = wave.payload_addr,
             .count_addr = wave.count_addr},
        .eth_chan = static_cast<chan_id_t>(wave.eth_chan),
        .plane = wave.plane,
        .direction = static_cast<RoutingDirection>(wave.direction),
        .generation = wave.generation,
        .peer_domain_id = wave.peer};
}

// Resume the local work of an unpublished begin attempt. Installed waves keep their count and generation.
std::vector<LocalDrain> resume_local_drains(
    ttsl::Span<const InterDomainPort> ports, ttsl::Span<const InterDomainDrainWave> waves, uint32_t target) {
    std::vector<LocalDrain> drains;
    for (size_t i = 0; i < ports.size(); ++i) {
        const auto& port = ports[i];
        const auto& wave = waves[i];
        const auto control = get_inter_domain_control(port);
        check_wave_target(port, control, target);
        const bool installed = control.wave_generation == wave.generation && control.marker_target == target;
        const bool not_installed = control.wave_generation == wave.generation - 1;
        TT_FATAL(
            control.peer_domain_id == wave.peer_domain_id && (installed || not_installed),
            "inter-domain: {} eth channel {} cannot resume drain towards domain {} (generation {}, current {})",
            port.node,
            port.eth_chan,
            wave.peer_domain_id,
            wave.generation,
            control.wave_generation);
        drains.push_back({port, control, wave.generation, !installed});
    }
    return drains;
}

}  // namespace

InterDomainPeerDrain::InterDomainPeerDrain(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t peer_domain_id) :
    mesh_device_(mesh_device), peer_domain_id_(peer_domain_id) {}

const std::vector<InterDomainDrainWave>& InterDomainPeerDrain::begin(std::chrono::milliseconds timeout) {
    auto& env = mesh_device_.impl().metal_env();
    const auto& context = env.full_world_distributed_context();
    DrainPhase phase = DrainPhase::Begin;
    if (state_ == State::Prepared) {
        phase = DrainPhase::Resume;
    } else if (state_ == State::Begun || state_ == State::Confirmed) {
        phase = DrainPhase::ReuseDescriptors;
    }
    const bool has_descriptors = phase == DrainPhase::ReuseDescriptors;
    const ttsl::Span<const InterDomainDrainWave> descriptors =
        has_descriptors ? ttsl::Span<const InterDomainDrainWave>(waves_) : ttsl::Span<const InterDomainDrainWave>{};
    agree_drain_phase(context, peer_domain_id_, phase, descriptors);
    drain_collective(context, "begin", [&] {
        check_drain_timeout(peer_domain_id_, timeout);
        TT_FATAL(
            state_ != State::Confirmed, "inter-domain: drain towards domain {} was already confirmed", peer_domain_id_);
        if (has_descriptors) {
            for (size_t i = 0; i < local_ports_.size(); ++i) {
                const auto& port = local_ports_[i];
                check_wave_identity(port, get_inter_domain_control(port), local_waves_[i], target_);
            }
        }
    });
    if (has_descriptors) {
        return waves_;
    }

    const InterDomainMesh* domain = nullptr;
    std::vector<DrainParticipant> mine;
    drain_collective(context, "membership", [&] {
        domain = &env.get_control_plane().get_fabric_context().get_inter_domain_mesh();
        local_chips_ = local_drain_chips(mesh_device_, peer_domain_id_);
        TT_FATAL(
            !local_chips_.empty() && local_chips_.size() <= domain->domain_chip.size(),
            "inter-domain: drain towards domain {} has {} local chips, expected between 1 and {}",
            peer_domain_id_,
            local_chips_.size(),
            domain->domain_chip.size());
        for (const auto& node : local_chips_) {
            mine.push_back({*node.mesh_id, node.chip_id});
        }
    });
    const auto participants = gather_drain_records<DrainParticipant>(context, mine);
    std::vector<LocalDrain> drains;
    drain_collective(context, "preflight", [&] {
        std::vector<FabricNodeId> nodes;
        nodes.reserve(participants.size());
        for (const auto& participant : participants) {
            nodes.emplace_back(MeshId{participant.mesh}, participant.chip);
        }
        domain->validate_drain_membership(nodes, peer_domain_id_);
        target_ = static_cast<uint32_t>(domain->domain_chip.size());
        if (state_ == State::Prepared) {
            drains = resume_local_drains(local_ports_, local_waves_, target_);
        } else {
            drains = prepare_local_drains(mesh_device_, local_chips_, peer_domain_id_, target_, false);
            local_ports_.clear();
            local_waves_.clear();
            for (const auto& drain : drains) {
                local_ports_.push_back(drain.port);
                local_waves_.push_back(describe_wave(drain, peer_domain_id_));
            }
        }
    });
    state_ = State::Prepared;

    std::vector<DrainWaveRecord> publish;
    drain_collective(context, "force", [&] {
        publish.reserve(local_waves_.size());
        std::ranges::transform(local_waves_, std::back_inserter(publish), encode_wave);
        force_local_drains(drains, peer_domain_id_, target_, timeout);
    });
    const auto records = gather_drain_records<DrainWaveRecord>(context, publish);
    drain_collective(context, "wave exchange", [&] {
        waves_.clear();
        std::ranges::transform(records, std::back_inserter(waves_), decode_wave);
    });
    state_ = State::Begun;
    return waves_;
}

bool InterDomainPeerDrain::claim_marker(const InterDomainDrainWave& wave, FabricNodeId source) {
    TT_FATAL(
        state_ == State::Begun && std::ranges::find(waves_, wave) != waves_.end(),
        "inter-domain: stale drain marker claim for {} eth channel {}, generation {}",
        wave.marker.exit_node,
        wave.eth_chan,
        wave.generation);
    TT_FATAL(
        source != wave.marker.exit_node && std::ranges::find(local_chips_, source) != local_chips_.end(),
        "inter-domain: drain marker producer {} must be a local non-exit chip for {} eth channel {}",
        source,
        wave.marker.exit_node,
        wave.eth_chan);
    return marker_claims_.emplace(wave.marker.exit_node, wave.eth_chan, source).second;
}

std::vector<InterDomainPort> InterDomainPeerDrain::confirm(std::chrono::milliseconds timeout) {
    const auto& context = mesh_device_.impl().metal_env().full_world_distributed_context();
    agree_drain_phase(context, peer_domain_id_, DrainPhase::Confirm, waves_);
    std::vector<InterDomainRouterControl> snapshots;
    drain_collective(context, "confirmation", [&] {
        check_drain_timeout(peer_domain_id_, timeout);
        TT_FATAL(state_ == State::Begun, "inter-domain: drain towards domain {} has no active waves", peer_domain_id_);
        const auto deadline = Clock::now() + timeout;
        std::string missing;
        for (size_t i = 0; i < local_ports_.size(); ++i) {
            const auto& port = local_ports_[i];
            const auto complete = wait_for_wave(port, local_waves_[i], target_, deadline);
            if (complete) {
                TT_FATAL(
                    complete->wave_drops_recorded == 0 || !drops_moved_since_confirmed(port, *complete),
                    "inter-domain: {} eth channel {} dropped packets after its drain was confirmed",
                    port.node,
                    port.eth_chan);
                snapshots.push_back(*complete);
            } else {
                missing += missing_wave(port);
            }
        }
        TT_FATAL(
            missing.empty(),
            "inter-domain: drain towards domain {} not confirmed within {} ms, routers left in DRAIN:{}",
            peer_domain_id_,
            timeout.count(),
            missing);
        for (const auto& wave : waves_) {
            for (const auto& source : local_chips_) {
                TT_FATAL(
                    source == wave.marker.exit_node ||
                        marker_claims_.contains({wave.marker.exit_node, wave.eth_chan, source}),
                    "inter-domain: chip {} has not claimed a drain marker for {} eth channel {}",
                    source,
                    wave.marker.exit_node,
                    wave.eth_chan);
            }
        }
    });
    drain_collective(context, "drop recording", [&] {
        for (size_t i = 0; i < local_ports_.size(); ++i) {
            record_wave(local_ports_[i], snapshots[i]);
        }
    });
    state_ = State::Confirmed;
    return local_ports_;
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
